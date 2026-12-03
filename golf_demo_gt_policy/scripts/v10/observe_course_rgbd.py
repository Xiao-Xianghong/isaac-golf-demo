"""Locate the hole and recover route geometry from calibrated RGB-D."""
from pathlib import Path
import sys,json,time,argparse,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import cv2
from PIL import Image
from golf_demo_gt_policy.scripts.perception import GolfObserver
from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames
from golf_demo_gt_policy.scripts.v6.observe_course_rgbd import field_crop,shift_candidate,fit_small_hole
from golf_demo_gt_policy.scripts.v9.debug_outputs import draw_debug
from golf_demo_gt_policy.scripts.v9.cloud_ports import world_cloud
from golf_demo_gt_policy.scripts.v10.observed_geometry import measure_objects, refine_measured_entry
from golf_demo_gt_policy.scripts.v9.coarse_route import routes


def observe(folder,device='cuda',observer=None,check_cancel=None):
    start=time.perf_counter();timings={};counts={'ball_position_estimates':0,'hole_position_estimates':0,'fine_entry_estimates':0,'component_template_fits':0,'sam_component_calls':0}
    def checkpoint():
        if check_cancel:check_cancel()
    rgb=np.array(Image.open(folder/'rgb.png').convert('RGB'));depth=np.load(folder/'depth_m.npy')
    frames=CoordinateFrames(json.loads((folder/'camera.json').read_text()));prior=json.loads((folder/'geometry_priors.json').read_text())
    strike_center_source=prior.get('strike_center_source','privileged_stationary_strike_center')
    putter_self_mask=prior.get('putter_self_mask')
    incoming_ball=prior.get('incoming_ball',False)
    # Only task dimensions and the gate toggle enter the route estimator.
    detect_gate=prior.get('scene_can_have_gate',True)
    prior={k:prior[k] for k in ['field_bounds_xy','ball_radius_m','hole_radius_m','strike_center_world_m']}
    prior['scene_can_have_gate']=detect_gate
    crop,offset=field_crop(rgb,frames,prior)
    Image.fromarray(crop).save(folder/'detector_crop.png')
    if observer is None:observer=GolfObserver(device)
    observer.detector.config=json.loads((Path(__file__).resolve().parents[2]/'config/text_prompts.json').read_text())
    observer.detector.config['targets'].pop('ball',None)
    checkpoint();stamp=time.perf_counter();heads=observer.detector.candidates(crop)
    timings['text_detection_s']=time.perf_counter()-stamp
    result={'source':'rgbd_coarse_ports','status':'PROCESSING','targets':{},'objects':[],'rejected_instances':[],
            'target_rejections':[],'course_text_detections':[],
            'field_crop_xyxy':[int(offset[0]),int(offset[1]),int(offset[0]+crop.shape[1]),int(offset[1]+crop.shape[0])]}
    (folder/'masks').mkdir(exist_ok=True);(folder/'sam_masks').mkdir(exist_ok=True)
    masks={};detections=rgb.copy();stamp=time.perf_counter()
    for name,head in heads.items():
        if check_cancel:check_cancel()
        accepted=False
        for candidate_index,proposal in enumerate(head['proposals']):
            if check_cancel:check_cancel()
            box=np.array(proposal['box'],dtype=float);box[0::2]=np.clip(box[0::2],0,crop.shape[1]-1);box[1::2]=np.clip(box[1::2],0,crop.shape[0]-1)
            c=dict(head,box=box.tolist(),point=((box[:2]+box[2:])/2).tolist(),detector_score=proposal['score'],detected_label=proposal['label'])
            c=shift_candidate(c,offset)
            try:
                corners=np.array([[c['box'][0],c['box'][1]],[c['box'][2],c['box'][1]],[c['box'][2],c['box'][3]],[c['box'][0],c['box'][3]]])
                rays=frames.backproject(corners,np.ones(4));wc=frames.matrix('camera','world');rw=rays@wc[:3,:3].T
                projected=wc[:3,3]+(-wc[2,3]/rw[:,2])[:,None]*rw
                expected=prior['hole_radius_m']
                if max(np.ptp(projected[:,:2],axis=0))>expected*5:raise RuntimeError('Text box is much larger than the known target size')
                mask,seg=observer.segment(rgb,c)
                Image.fromarray(mask.astype(np.uint8)*255).save(folder/'sam_masks'/f'{name}_candidate_{candidate_index+1:02d}.png')
                position,geometry=fit_small_hole(mask,frames,expected,depth)
            except RuntimeError as exc:
                result['target_rejections'].append({'target':name,'box':c['box'],'score':proposal['score'],'label':proposal['label'],'reason':str(exc)})
                print('V9_TARGET_REJECT '+json.dumps(result['target_rejections'][-1]),flush=True)
                continue
            counts[name+'_position_estimates']+=1
            masks[name]=mask
            result['targets'][name]={'position_world_m':position.tolist(),'position_robot_base_m':frames.transform_points(position,'world','base').tolist(),
                'position_camera_optical_m':frames.transform_points(position,'world','camera').tolist(),'geometry':geometry,'segmentation':seg}
            x0,y0,x1,y1=np.rint(c['box']).astype(int);cv2.rectangle(detections,(x0,y0),(x1,y1),(255,90,0),2)
            cv2.putText(detections,name,(x0,max(15,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,90,0),1)
            accepted=True;break
        if not accepted:raise RuntimeError('No '+name+' text candidate passed RGB-D/known-geometry validation')
    timings['ball_hole_once_s']=time.perf_counter()-stamp
    Image.fromarray(detections).save(folder/'text_detection_overlay.png')
    stamp=time.perf_counter();cloud=world_cloud(depth,frames)
    ball = np.asarray(prior['strike_center_world_m'])
    radius = prior['ball_radius_m']
    component_depth = depth
    if putter_self_mask is not None:
        transform = np.asarray(putter_self_mask['world_to_local'])
        local = cloud @ transform[:3,:3].T + transform[:3,3]
        component_depth = depth.copy()
        for bounds in putter_self_mask['bounds']:
            low,high = np.asarray(bounds)
            inside = np.all((local>=low-.003) & (local<=high+.003),axis=-1)
            component_depth[inside] = np.nan
    foreground_ball = ball
    if incoming_ball:
        from golf_demo_gt_policy.scripts.v11.incoming_ball import MAX_START_DISTANCE
        from golf_demo_gt_policy.scripts.v11.tracking import measure_ball

        lo, hi = np.asarray(prior['field_bounds_xy'])
        bounds = (max(lo[0], ball[0]-MAX_START_DISTANCE), min(hi[0], ball[0]+MAX_START_DISTANCE))
        measured = measure_ball(0., cloud, radius, bounds, hi[1])
        foreground_ball = measured.world if measured else None
        if measured:
            result['parked_ball_observation'] = {'world_m': list(measured.world), 'box_xywh': list(measured.box)}
    result['targets']['ball'] = {
        'source':strike_center_source,
        'position_world_m':ball.tolist(),
        'position_robot_base_m':frames.transform_points(ball,'world','base').tolist(),
        'position_camera_optical_m':frames.transform_points(ball,'world','camera').tolist(),
        'geometry':{'radius_m':radius},
    }
    timings['point_cloud_s']=time.perf_counter()-stamp
    stamp=time.perf_counter()
    points_by_id={}
    for item,mask,points in measure_objects(cloud,component_depth,prior,foreground_ball,rgb,checkpoint=checkpoint):
        identifier=item['id']
        result['objects'].append(item)
        masks[identifier]=mask
        points_by_id[identifier]=points
        item['mask_source']='metric RGB-D geometry'
    timings['coarse_ports_s']=time.perf_counter()-stamp
    selected=None;fine_cache={};rejections=[];coarse_routes=[];stamp=time.perf_counter()
    for route in routes(ball,result['targets']['hole']['position_world_m'],result['objects'],radius,
                        short_observed_connectors=detect_gate or incoming_ball):
        checkpoint();coarse_routes.append(copy.deepcopy(route))
        if not route['components']:selected=route;break
        first=route['components'][0];key=(first['object_id'],first['reverse'])
        if key not in fine_cache:
            fine_start=time.perf_counter()
            item=next(o for o in result['objects'] if o['id']==first['object_id'])
            counts['fine_entry_estimates']+=1
            try:
                fine_cache[key]=refine_measured_entry(item,first,points_by_id[item['id']],ball,radius)
            except RuntimeError as exc:fine_cache[key]={'error':str(exc)}
            timings['fine_first_entry_s']=timings.get('fine_first_entry_s',0.)+time.perf_counter()-fine_start
        fine=fine_cache[key]
        if 'error' in fine:
            rejections.append({'object_id':key[0],'reverse':key[1],'reason':fine['error']});continue
        route['coarse_components']=copy.deepcopy(route['components'])
        first['entry_xy_m']=fine['entry_xy_m'];first['entry_direction_xy']=fine['entry_direction_xy'];first['path_xy_m'][0]=fine['entry_xy_m']
        p=np.array(fine['entry_xy_m']);delta=p-ball[:2];direction=delta/np.linalg.norm(delta)
        route['aim'].update(target_world_m=[*p,0.],direction_world=[*direction,0.],distance_m=float(np.linalg.norm(delta)))
        route['first_entry_refinement']=fine;selected=route;break
    timings['route_and_selected_entry_s']=time.perf_counter()-stamp
    result['route']=selected or {'status':'NO_ROUTE','source':'coarse_observed_ports','components':[],
                                'reason':'No coarse connected route with a measurable first entrance','gate_timing_planned':False}
    if not detect_gate:
        for route in [result['route'],*coarse_routes]:
            route.pop('gate_timing_planned',None)
    result['status']=result['route']['status'];result['refinement_rejections']=rejections
    if selected:result['aim']=selected['aim']
    result['scene']={'objects':result['objects'],'geometry_priors':prior}
    result['inputs']=['RGB','optical-Z depth','camera/base calibration','field bounds and known ball and hole dimensions']
    result['pose_convention']='Observed footprint center and heading of first traversal. Use port tangents for travel directions.'
    result['timings']=timings;result['operation_counts']=counts
    result['inference_seconds']=time.perf_counter()-start
    (folder/'coarse_routes.json').write_text(json.dumps(coarse_routes,indent=2))
    (folder/'first_entry_refinement.json').write_text(json.dumps(result['route'].get('first_entry_refinement',{}),indent=2))
    stamp=time.perf_counter();draw_debug(result,masks,rgb,frames,folder)
    timings['debug_outputs_s']=time.perf_counter()-stamp
    result['total_observation_seconds']=time.perf_counter()-start
    for filename,data in [('objects.json',result['objects']),('ports.json',{o['id']:o['traversals'] for o in result['objects']}),
                          ('route.json',result['route']),('perception.json',result)]:
        (folder/filename).write_text(json.dumps(data,indent=2)+'\n')
    print('V9_OBSERVATION_DONE '+json.dumps({'status':result['status'],'objects':len(result['objects']),'seconds':result['inference_seconds'],'counts':counts}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    observe(args.input,args.device)
