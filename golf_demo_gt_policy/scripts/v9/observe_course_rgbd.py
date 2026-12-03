"""V9: targets once, bounded geometry completion, one precise first entrance."""
from pathlib import Path
import sys,json,time,argparse,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import cv2
from PIL import Image
from golf_demo_gt_policy.scripts.perception import GolfObserver,fit_ball
from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames
from golf_demo_gt_policy.scripts.v6.observe_course_rgbd import field_crop,shift_candidate,fit_small_hole,course_text_boxes,box_iou,sam_instance
from golf_demo_gt_policy.scripts.v9.debug_outputs import draw_debug
from golf_demo_gt_policy.scripts.v9.cloud_ports import world_cloud,metric_instances,coarse_object,refine_entry,voxel_occupancy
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
    stationary_gate_course=prior.get('stationary_gate_course',False)
    parked_ball=prior.get('observed_parked_ball_m')
    # Known dimensions only; no enabled/count/role/pose or actuator state.
    prior={k:prior[k] for k in ['field_bounds_xy','ball_radius_m','hole_radius_m','components','strike_center_world_m']}
    detect_gate='lift_gate' in prior['components']
    crop,offset=field_crop(rgb,frames,prior)
    Image.fromarray(crop).save(folder/'detector_crop.png')
    if observer is None:observer=GolfObserver(device)
    observer.detector.config=json.loads((Path(__file__).resolve().parents[2]/'config/text_prompts.json').read_text())
    if incoming_ball:
        observer.detector.config['targets'].pop('ball',None)
    checkpoint();stamp=time.perf_counter();heads=observer.detector.candidates(crop);text_boxes=course_text_boxes(observer,crop,offset,detect_gate)
    timings['text_detection_s']=time.perf_counter()-stamp
    result={'source':'rgbd_coarse_ports','status':'PROCESSING','targets':{},'objects':[],'rejected_instances':[],
            'target_rejections':[],'course_text_detections':text_boxes,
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
                expected=prior['ball_radius_m'] if name=='ball' else prior['hole_radius_m']
                if max(np.ptp(projected[:,:2],axis=0))>expected*5:raise RuntimeError('Text box is much larger than the known target size')
                mask,seg=observer.segment(rgb,c)
                Image.fromarray(mask.astype(np.uint8)*255).save(folder/'sam_masks'/f'{name}_candidate_{candidate_index+1:02d}.png')
                if name=='ball':
                    position,geometry=fit_ball(mask,depth,frames)
                    if abs(geometry['fitted_radius_m']-prior['ball_radius_m'])>.005:raise RuntimeError('Sphere fit disagrees with known ball size')
                    geometry['radius_m']=geometry['fitted_radius_m']
                else:position,geometry=fit_small_hole(mask,frames,prior['hole_radius_m'],depth)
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
    sampled_ball = result['targets'].get('ball',{'geometry':{}})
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
    foreground_ball = sampled_ball.get('position_world_m',parked_ball)
    valid,regions=metric_instances(cloud,component_depth,prior,foreground_ball)
    if not incoming_ball:
        result['captured_ball'] = sampled_ball
    result['targets']['ball'] = {
        **sampled_ball, 'source':strike_center_source,
        'position_world_m':ball.tolist(),
        'position_robot_base_m':frames.transform_points(ball,'world','base').tolist(),
        'position_camera_optical_m':frames.transform_points(ball,'world','camera').tolist(),
        'geometry':{**sampled_ball['geometry'],'radius_m':radius},
    }
    timings['point_cloud_and_regions_s']=time.perf_counter()-stamp
    Image.fromarray(valid.astype(np.uint8)*255).save(folder/'rgbd_foreground_mask.png')
    claimed=np.zeros(valid.shape,bool);instances=[];stamp=time.perf_counter()
    regions.sort(key=lambda pair:len(pair[1]),reverse=True)
    region_labels=np.zeros(valid.shape,np.int32)
    for label,(mask,_) in enumerate(regions,1):region_labels[mask]=label
    def association(a,b):
        if max(a[:,2].max(),b[:,2].max())>.10 or abs(a[:,2].max()-b[:,2].max())>.015:return False
        axes=[];lengths=[]
        for pts in [a,b]:
            _,v=np.linalg.eigh(np.cov(pts[:,:2].T));axis=v[:,-1];axes.append(axis)
            lengths.append(float(np.ptp(pts[:,:2]@axis)))
        if abs(axes[0]@axes[1])<np.cos(np.radians(18)) or min(lengths)<.07 or min(lengths)/max(lengths)<.5:return False
        delta=np.mean(a[:,:2],axis=0)-np.mean(b[:,:2],axis=0);axis=axes[0]
        return abs(delta@axis)<max(lengths)*.3 and abs(np.cross(delta,axis))<.085
    # SAM is run once per extracted component. Its full mask can join depth
    # fragments of that same component; claimed pixels avoid repeated work.
    for region,_ in regions:
        remaining=region&~claimed
        if np.count_nonzero(remaining)<80:continue
        for _ in range(3):
            checkpoint()
            if np.count_nonzero(remaining)<80:break
            v,u=np.nonzero(remaining);bounds=[u.min(),v.min(),u.max(),v.max()]
            boxes=[b for b in text_boxes if (b['box'][2]-b['box'][0])*(b['box'][3]-b['box'][1])<rgb.shape[0]*rgb.shape[1]*.35]
            match=max(boxes,key=lambda b:box_iou(b['box'],bounds)) if boxes else None
            if match is not None and box_iou(match['box'],bounds)<.06:match=None
            proposal=remaining
            if match is not None:
                x0,y0,x1,y1=match['box'];inside=(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)
                if inside.sum()>=30:
                    proposal=np.zeros_like(valid);proposal[v[inside],u[inside]]=True
            residual=None
            try:
                if match is not None:
                    v0,u0=np.nonzero(proposal);center=(np.array(match['box'][:2])+match['box'][2:])/2
                    j=np.argmin((u0-center[0])**2+(v0-center[1])**2)
                    sam,seg=observer.segment(rgb,dict(box=match['box'],point=[int(u0[j]),int(v0[j])],
                        prompt_source='text box and observed depth instance',text_prompt=match['text_prompt'],
                        detector_score=match['score'],detected_label=match['label'],proposals=[match]))
                else:sam,seg=sam_instance(observer,rgb,proposal)
                counts['sam_component_calls']+=1
                supported=remaining.copy()
                inside=remaining&sam;fraction=np.count_nonzero(inside)/np.count_nonzero(remaining)
                if .20<fraction<.80:
                    # A connected depth region can contain two neighboring
                    # parts. Existing SAM already separates them: keep that
                    # boundary rather than merging the whole region back in.
                    from scipy.spatial import cKDTree
                    v1,u1=np.nonzero(remaining)
                    distance=cKDTree(cloud[inside,:2]).query(cloud[remaining,:2])[0]
                    selected=distance<.003
                    remainder=np.zeros_like(valid);remainder[v1[~selected],u1[~selected]]=True
                    if remainder.sum()>250 and max(np.ptp(cloud[remainder,:2],axis=0))>.07:
                        a=cloud[remaining,:2][selected];b=cloud[remainder,:2]
                        _,va=np.linalg.eigh(np.cov(a.T));_,vb=np.linalg.eigh(np.cov(b.T))
                        axis=va[:,-1];delta=a.mean(axis=0)-b.mean(axis=0)
                        separate=(abs(axis@vb[:,-1])<np.cos(np.radians(30)) or
                                  abs(delta@axis)>.40*min(np.ptp(a@axis),np.ptp(b@axis)))
                        if separate and np.linalg.norm(delta)>.07:
                            supported=np.zeros_like(valid);supported[v1[selected],u1[selected]]=True
                            residual=remainder
                # A 2D SAM mask may cover another object behind this one. Keep
                # metric regions separate, joining only parallel rail/deck
                # fragments that SAM associates with the same component.
                current_points=cloud[supported]
                for label in np.unique(region_labels[sam&valid]):
                    if label==0:continue
                    other=regions[int(label)-1][0]
                    if np.count_nonzero(other&region)==np.count_nonzero(other):continue
                    if not other.any() or not association(current_points,cloud[other]):continue
                    if np.count_nonzero(sam&other)>.20*np.count_nonzero(other):supported|=other
                mask_source='metric point-cloud groups; SAM fragment association'
                Image.fromarray(sam.astype(np.uint8)*255).save(folder/'sam_masks'/f'component_{counts["sam_component_calls"]:02d}.png')
            except RuntimeError as exc:
                supported=proposal;seg={'error':str(exc)};mask_source='observed depth region; SAM failed'
            checkpoint()
            if np.count_nonzero(supported)<60:break
            keep=[]
            for old in instances:
                if np.count_nonzero(old[0]&supported)>=30:supported|=old[0]
                else:keep.append(old)
            instances=keep
            instances.append((supported,seg,match,mask_source));claimed|=supported
            if residual is not None:
                instances.append((residual,{'source':'observed remainder of a SAM-split metric region'},None,
                                  'depth region separated by existing SAM; no additional model call'))
                claimed|=residual
            remaining=remaining&~claimed
            if np.count_nonzero(remaining)<max(80,.08*np.count_nonzero(region)):break
    timings['component_sam_s']=time.perf_counter()-stamp
    stamp=time.perf_counter();points_by_id={}
    from golf_demo_gt_policy.scripts.v9.bounded_geometry import reconstruct,refine_first
    from golf_demo_gt_policy.scripts.v9.court_layout import point_distances
    geometry_instances=instances
    if stationary_gate_course and 'arc_barrier' in prior['components']:
        # The horizontal top of a low arc can stay visible when its depth
        # cluster is joined to an adjacent bridge or ramp.
        arc_height=prior['components']['arc_barrier']['parameters']['height_m']
        top_depth=np.where(valid&(np.abs(cloud[:,:,2]-arc_height)<.00025),depth,np.nan)
        _,top_regions=metric_instances(cloud,top_depth,prior,None)
        geometry_instances=instances+[(mask,None,None,'arc top slice')
                                      for mask,points in top_regions if len(points)>=150]
    completed,geometry_stats=reconstruct(cloud,valid,geometry_instances,prior,frames,depth,checkpoint)
    counts['component_template_fits']=geometry_stats['fits']+geometry_stats['refinements']
    result['geometry_completion_stats']=geometry_stats
    assigned=np.zeros_like(valid)
    for item,mask,points in completed:
        identifier=item['id'];masks[identifier]=mask;points_by_id[identifier]=points
        item['mask_source']='observed RGB-D points agreeing with bounded analytic geometry'
        item['segmentation']={'source':'existing SAM/metric proposals; bounded geometry completion'}
        result['objects'].append(item);assigned|=mask
    if detect_gate:
        # The metric high-frame extraction owns gate identity. SAM may split
        # its posts/leaf; those parts must not become overlapping gate objects.
        for mask,points in regions:
            if len(points) and points[:,2].max()>.09:
                identifier=f'object_{len(result["objects"])+1:02d}'
                item=coarse_object(identifier,points,radius)
                masks[identifier]=mask;points_by_id[identifier]=points
                item['mask_source']='observed tall frame';result['objects'].append(item);assigned|=mask
    # Keep unexplained observed geometry as occupied space; never drop it to
    # manufacture a route. Points inside completed footprints belong to those
    # objects even when their sampled surface is slightly noisy.
    remaining=valid&~assigned;vv,uu=np.nonzero(remaining)
    outside=np.ones(len(vv),bool)
    for obj in result['objects']:
        outside&=point_distances(cloud[vv,uu,:2],np.array(obj['footprint_xy_m']))>.002
    remaining[vv[~outside],uu[~outside]]=False
    for original,_,_,_ in instances:
        mask=original&remaining
        if mask.sum()<150:continue
        identifier=f'object_{len(result["objects"])+1:02d}';points=cloud[mask]
        item=coarse_object(identifier,points,radius,detect_gate);item['traversals']=[]
        item['footprint_xy_m'],item['observed_voxels_m']=voxel_occupancy(points)
        item['mask_source']='unexplained observed foreground; occupancy only'
        masks[identifier]=mask;points_by_id[identifier]=points;result['objects'].append(item)
    timings['coarse_ports_s']=time.perf_counter()-stamp
    selected=None;fine_cache={};rejections=[];coarse_routes=[];stamp=time.perf_counter()
    for route in routes(ball,result['targets']['hole']['position_world_m'],result['objects'],radius,
                        short_gate_connectors=stationary_gate_course):
        checkpoint();coarse_routes.append(copy.deepcopy(route))
        if not route['components']:selected=route;break
        first=route['components'][0];key=(first['object_id'],first['reverse'])
        if key not in fine_cache:
            fine_start=time.perf_counter()
            item=next(o for o in result['objects'] if o['id']==first['object_id'])
            counts['fine_entry_estimates']+=1
            try:
                fine_cache[key]=(refine_first(item,first,points_by_id[item['id']],ball,prior) if 'component_type' in item
                                 else refine_entry(item,first,points_by_id[item['id']],ball,radius))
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
    result['inputs']=['RGB','optical-Z depth','camera/base calibration','field bounds and known component/target dimensions']
    result['pose_convention']='Observed XY occupancy center and world-aligned box; bounded geometry pose separately recorded. Use port tangents for travel directions.'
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
