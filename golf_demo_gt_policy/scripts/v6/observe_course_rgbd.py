"""V6 worker: RGB-D/text + SAM + known geometry, no USD or object poses."""
from pathlib import Path
import sys,json,time,argparse,math,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import cv2,numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from golf_demo_gt_policy.scripts.perception import GolfObserver,fit_ball
from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames
from golf_demo_gt_policy.scripts.v6.vision_course_geometry import world_cloud,foreground_instances,fit_instance,separate_instances,make_observed_object
from golf_demo_gt_policy.scripts.v6.vision_course_route import search_route


def field_crop(rgb,frames,prior):
    lo,hi=np.asarray(prior['field_bounds_xy']);xy=np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [0.,.08]])
    uv=frames.project(frames.transform_points(xy,'world','camera'))
    low=np.maximum(0,np.floor(uv.min(axis=0)-24).astype(int));high=np.minimum([rgb.shape[1],rgb.shape[0]],np.ceil(uv.max(axis=0)+24).astype(int))
    x0,y0=low;x1,y1=high
    return rgb[y0:y1,x0:x1].copy(),np.array([x0,y0])

def shift_candidate(c,offset):
    c=dict(c);c['box']=(np.asarray(c['box'])+np.tile(offset,2)).tolist();c['point']=(np.asarray(c['point'])+offset).tolist()
    return c

def fit_small_hole(mask,frames,expected,depth):
    v,u=np.nonzero(mask&np.isfinite(depth)&(depth>0))
    observed=frames.transform_points(frames.backproject(np.column_stack([u+.5,v+.5]),depth[v,u]),'camera','world')
    if len(observed)<10 or np.mean(observed[:,2]<-.003)<.10:raise RuntimeError('Hole candidate has no observed below-ground cavity')
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    boundary=max(contours,key=cv2.contourArea).reshape(-1,2)+.5
    rays=frames.backproject(boundary,np.ones(len(boundary)));wc=frames.matrix('camera','world');directions=rays@wc[:3,:3].T
    points=wc[:3,3]+(-wc[2,3]/directions[:,2])[:,None]*directions;xy=points[:,:2]
    center=xy.mean(axis=0)
    result=least_squares(lambda x:np.linalg.norm(xy-x[:2],axis=1)-x[2],np.r_[center,expected],loss='soft_l1',f_scale=.001)
    r=float(result.x[2]);rms=float(np.sqrt(np.mean(result.fun**2)))
    if not expected*.5<r<expected*1.6 or rms>.006:raise RuntimeError(f'Hole fit rejected: r={r:.4f}, residual={rms:.4f}')
    return np.r_[result.x[:2],0.],{'radius_m':r,'fitted_opening_radius_m':r,'rim_rms_m':rms}



def course_text_boxes(observer,crop,offset,detect_gate=True):
    text='curved wall. arched bridge. wavy ramp. curved ramp. cylinder. rectangular block.'
    if detect_gate:
        text += ' lifting gate. door frame.'
    detector=observer.detector
    inputs=detector.processor(images=Image.fromarray(crop),text=text,return_tensors='pt').to(observer.device)
    with observer.torch.inference_mode():outputs=detector.model(**inputs)
    parsed=detector.processor.post_process_grounded_object_detection(outputs,inputs.input_ids,
        box_threshold=.18,text_threshold=.18,target_sizes=[crop.shape[:2]])[0]
    boxes=[]
    for box,score,label in zip(parsed['boxes'].cpu(),parsed['scores'].cpu(),parsed['labels']):
        boxes.append({'box':(box.numpy()+np.tile(offset,2)).tolist(),'score':float(score),'label':label,'text_prompt':text})
    return boxes


def box_iou(a,b):
    a=np.asarray(a);b=np.asarray(b);overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(overlap/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-overlap))


def sam_instance(observer,rgb,proposal,text_box=None):
    v,u=np.nonzero(proposal);x0,y0=max(0,u.min()-12),max(0,v.min()-12);x1,y1=min(rgb.shape[1],u.max()+13),min(rgb.shape[0],v.max()+13)
    chosen=np.array([u.min(),v.min(),u.max(),v.max()],dtype=float)
    if text_box is not None:
        candidate=np.array(text_box['box'])
        if candidate[0]>=x0 and candidate[1]>=y0 and candidate[2]<x1 and candidate[3]<y1:chosen=candidate
    ids=np.linspace(0,len(u)-1,min(3,len(u))).astype(int);point=np.column_stack([u[ids]-x0,v[ids]-y0]).astype(float)
    with observer.torch.inference_mode(),observer.torch.autocast(observer.device,dtype=observer.torch.bfloat16):
        observer.predictor.set_image(rgb[y0:y1,x0:x1])
        masks,scores,_=observer.predictor.predict(point_coords=point,point_labels=np.ones(len(point)),
            box=chosen-np.array([x0,y0,x0,y0])+[-3,-3,3,3],multimask_output=False)
    mask=np.zeros(proposal.shape,bool);mask[y0:y1,x0:x1]=masks[0]
    return mask,{'sam_score':float(scores[0]),'crop_box_xyxy':[int(x0),int(y0),int(x1),int(y1)],'prompt_source':'text box + observed RGB-D points' if text_box is not None else 'observed RGB-D foreground instance; no GT instance IDs'}


def draw_debug(result,masks,rgb,frames,folder):
    overlay=rgb.copy();poses=rgb.copy();ports=rgb.copy();rng=np.random.default_rng(8)
    def pixel(p):return tuple(np.rint(frames.project(frames.transform_points(np.asarray(p),'world','camera'))).astype(int))
    def label(im,text,point,color=(255,255,255),scale=.46):
        cv2.putText(im,text,point,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(im,text,point,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    for number,item in enumerate(result['objects'],1):
        identifier=item['id'];mask=masks[identifier];color=tuple(map(int,rng.integers(60,255,3)))
        overlay[mask]=(.55*overlay[mask]+.45*np.array(color)).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color,1)
        xy=np.asarray(item['translation_xy_m']);center=pixel(np.r_[xy,.02]);name=item['name']
        label(overlay,f'O{number}',tuple(np.array(center)+[0,-8]),color)
        legend=(820,110+number*52)
        for image in [overlay,poses,ports]:
            label(image,f'O{number} {identifier}',legend,color,.62)
            label(image,f'XY=({xy[0]:.3f},{xy[1]:.3f}) yaw={math.degrees(item["yaw_rad"]):.1f} deg',(legend[0],legend[1]+22),color,.47)
        yaw=item['yaw_rad'];label(poses,f'O{number}',center,color)
        if name=='lift_gate':
            state='OPEN' if item['observed_open'] else 'CLOSED'
            label(poses,f'{state}: bottom {item["observed_bottom_gap_m"]*1000:.1f}mm',tuple(np.array(center)+[0,-25]),color,.5)
        for angle,c in [(yaw,(255,60,60)),(yaw+np.pi/2,(60,120,255))]:
            end=pixel(np.r_[xy+.07*np.array([np.cos(angle),np.sin(angle)]),.02]);cv2.arrowedLine(poses,center,end,c,2,tipLength=.2)
        ts=item.get('traversals',[])
        if ts:
            t=ts[0]
            for key,c in [('entry',(40,255,80)),('exit',(255,80,40))]:
                p=np.asarray(t[key+'_xy_m']);d=np.asarray(t[key+'_direction_xy']);a=pixel(np.r_[p,.008]);b=pixel(np.r_[p+.07*d,.008])
                cv2.circle(ports,a,4,c,-1);cv2.arrowedLine(ports,a,b,c,2,tipLength=.25);label(ports,f'O{number}'+(' A' if key=='entry' else ' B'),a,c,.36)
    for name,c in [('ball',(255,255,255)),('hole',(255,150,40))]:
        if name in result.get('targets',{}):
            p=pixel(result['targets'][name]['position_world_m']);cv2.circle(ports,p,5,c,-1);label(ports,name,p,c)
    route=result.get('route',{})
    routeim=rgb.copy();chain=route.get('components',[])
    if route.get('status')=='OK':
        cursor=np.asarray(result['targets']['ball']['position_world_m'])[:2]
        for index,t in enumerate(chain):
            entry=np.asarray(t['entry_xy_m']);cv2.arrowedLine(routeim,pixel(np.r_[cursor,.01]),pixel(np.r_[entry,.01]),(255,40,220),3,tipLength=.1)
            path=np.asarray(t['path_xy_m']);uv=np.array([pixel(np.r_[p,.01]) for p in path],np.int32);cv2.polylines(routeim,[uv],False,(255,40,220),3)
            label(routeim,f'R{index+1}',pixel(np.r_[entry,.035]),(255,80,240));cursor=np.asarray(t['exit_xy_m'])
            for key,color in [('entry',(40,255,80)),('exit',(255,80,40))]:
                p=np.asarray(t[key+'_xy_m']);d=np.asarray(t[key+'_direction_xy'])
                a=pixel(np.r_[p,.008]);b=pixel(np.r_[p+.065*d,.008]);cv2.circle(routeim,a,4,color,-1);cv2.arrowedLine(routeim,a,b,color,2,tipLength=.25)
                label(routeim,f'R{index+1} '+('IN' if key=='entry' else 'OUT'),tuple(np.array(a)+[4,-5]),color,.4)
            label(routeim,f'R{index+1} '+t['object_id'],(820,140+index*35),(255,80,240),.65)
        hole=np.asarray(result['targets']['hole']['position_world_m'])[:2];cv2.arrowedLine(routeim,pixel(np.r_[cursor,.01]),pixel(np.r_[hole,.01]),(255,40,220),3,tipLength=.1)
    label(routeim,'ROUTE: '+route.get('status','not searched')+' | gate timing not planned',(30,35),(255,80,240),.8)
    label(ports,'A/B: template reference; bidirectional parts are assigned IN/OUT in route view',(800,65),(255,255,255),.52)
    for name,im in [('segmentation_overlay',overlay),('poses_overlay',poses),('ports_overlay',ports),('route_overlay',routeim)]:Image.fromarray(im).save(folder/(name+'.png'))
    crop=result['field_crop_xyxy'];cropped=Image.fromarray(routeim).crop(tuple(crop));cropped.resize((1600,round(1600*cropped.height/cropped.width))).save(folder/'route_crop.png')
    draw_bev(result,folder)
    for identifier,mask in masks.items():Image.fromarray(mask.astype(np.uint8)*255).save(folder/'masks'/(identifier+'.png'))


def draw_bev(result,folder):
    prior=result['scene']['geometry_priors'];lo,hi=np.array(prior['field_bounds_xy']);scale=550.
    width=int((hi[0]-lo[0])*scale)+400;height=int((hi[1]-lo[1])*scale)+100
    image=np.full((height,width,3),245,np.uint8)
    def uv(p):return (int(30+(p[0]-lo[0])*scale),int(45+(hi[1]-p[1])*scale))
    cv2.rectangle(image,uv([lo[0],hi[1]]),uv([hi[0],lo[1]]),(185,220,185),-1)
    rng=np.random.default_rng(8)
    chosen={t['object_id']:t for t in result.get('route',{}).get('components',[])}
    for index,obj in enumerate(result['objects'],1):
        color=tuple(map(int,rng.integers(60,220,3)))
        for polygon in obj['footprint_xy_m']:cv2.fillPoly(image,[np.array([uv(p) for p in polygon],np.int32)],color)
        center=uv(obj['translation_xy_m']);cv2.putText(image,f'O{index}',center,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),2)
        for t in ([chosen[obj['id']]] if obj['id'] in chosen else obj.get('traversals',[])[:1]):
            for key,c in [('entry',(0,150,0)),('exit',(220,40,0))]:
                p=np.array(t[key+'_xy_m']);d=np.array(t[key+'_direction_xy']);cv2.arrowedLine(image,uv(p),uv(p+.08*d),c,2,tipLength=.25)
        line=f'O{index} {obj["name"]}'
        cv2.putText(image,line,(int(30+(hi[0]-lo[0])*scale)+12,35+index*45),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1,cv2.LINE_AA)
    for name in ['ball','hole']:
        if name in result['targets']:
            p=result['targets'][name]['position_world_m'];cv2.circle(image,uv(p),6,(20,20,20),-1);cv2.putText(image,name,uv(np.array(p[:2])+[.02,.02]),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
    route=result.get('route',{})
    if route.get('status')=='OK':
        cursor=np.array(result['targets']['ball']['position_world_m'])[:2]
        for t in route['components']:
            entry=t['entry_xy_m'];cv2.arrowedLine(image,uv(cursor),uv(entry),(210,0,180),3,tipLength=.1)
            cv2.polylines(image,[np.array([uv(p) for p in t['path_xy_m']],np.int32)],False,(210,0,180),3);cursor=t['exit_xy_m']
        cv2.arrowedLine(image,uv(cursor),uv(result['targets']['hole']['position_world_m']),(210,0,180),3,tipLength=.1)
    cv2.putText(image,'Observed XY map | '+route.get('status',''),(30,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),2)
    Image.fromarray(image).save(folder/'world_xy_debug.png')


def observe(folder,device='cuda',observer=None,check_cancel=None):
    start=time.perf_counter();rgb=np.array(Image.open(folder/'rgb.png').convert('RGB'));depth=np.load(folder/'depth_m.npy')
    cal=json.loads((folder/'camera.json').read_text());prior=json.loads((folder/'geometry_priors.json').read_text());frames=CoordinateFrames(cal)
    crop,offset=field_crop(rgb,frames,prior);Image.fromarray(crop).save(folder/'detector_crop.png')
    if observer is None:
        print('V6_LOADING_MODELS',flush=True)
        observer=GolfObserver(device)
    else:
        print('V6_REUSING_MODELS',flush=True)
        # Parameters/prompts may change between rounds; weights stay loaded.
        prompts=Path(__file__).resolve().parents[2]/'config/text_prompts.json'
        observer.detector.config=json.loads(prompts.read_text())
    if check_cancel:check_cancel()
    heads=observer.detector.candidates(crop)
    text_boxes=course_text_boxes(observer,crop,offset)
    print('V6_MODELS_READY',flush=True)
    result={'course_text_detections':text_boxes,'source':'rgbd_text_template','status':'PROCESSING','inputs':['RGB','optical-Z depth','camera/base calibration','known component geometry priors'],
        'field_crop_xyxy':[int(offset[0]),int(offset[1]),int(offset[0]+crop.shape[1]),int(offset[1]+crop.shape[0])],
        'targets':{},'objects':[],'rejected_instances':[]};masks={}
    (folder/'masks').mkdir(exist_ok=True);(folder/'sam_masks').mkdir(exist_ok=True)
    detections=rgb.copy()
    result['target_rejections']=[]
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
                print('V6_TARGET_REJECT '+json.dumps(result['target_rejections'][-1]),flush=True)
                continue
            masks[name]=mask
            result['targets'][name]={'position_world_m':position.tolist(),'position_robot_base_m':frames.transform_points(position,'world','base').tolist(),
                'position_camera_optical_m':frames.transform_points(position,'world','camera').tolist(),'geometry':geometry,'segmentation':seg}
            x0,y0,x1,y1=np.rint(c['box']).astype(int);cv2.rectangle(detections,(x0,y0),(x1,y1),(255,90,0),2)
            cv2.putText(detections,name,(x0,max(15,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,90,0),1)
            accepted=True;break
        if not accepted:raise RuntimeError('No '+name+' text candidate passed RGB-D/known-geometry validation')
    for rejected in result['target_rejections']:
        x0,y0,x1,y1=np.rint(rejected['box']).astype(int);cv2.rectangle(detections,(x0,y0),(x1,y1),(255,40,40),1)
        cv2.putText(detections,'rejected '+rejected['target'],(x0,max(16,y0-6)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,40,40),1)
    for box in text_boxes:
        x0,y0,x1,y1=np.rint(box['box']).astype(int)
        cv2.rectangle(detections,(x0,y0),(x1,y1),(40,150,255),1)
        cv2.putText(detections,box['label'],(x0,y1+12),cv2.FONT_HERSHEY_SIMPLEX,.38,(40,150,255),1)
    Image.fromarray(detections).save(folder/'text_detection_overlay.png')
    if check_cancel:check_cancel()
    cloud=world_cloud(depth,frames);foreground,instances=foreground_instances(cloud,depth,prior,np.array(result['targets']['ball']['position_world_m']),check_cancel=check_cancel)
    Image.fromarray(foreground.astype(np.uint8)*255).save(folder/'rgbd_foreground_mask.png')
    instances=separate_instances(cloud,instances,prior,check_cancel=check_cancel)
    counts={}
    for index,(proposal,points,best,fits) in enumerate(instances):
        if check_cancel:check_cancel()
        print(f'V6_INSTANCE {index+1}/{len(instances)} points={len(points)}',flush=True)
        v,u=np.nonzero(proposal);observed_box=[u.min(),v.min(),u.max(),v.max()]
        matching=max(text_boxes,key=lambda b:box_iou(b['box'],observed_box)) if text_boxes else None
        if matching is not None and box_iou(matching['box'],observed_box)<.3:matching=None
        try:
            sam,seg=sam_instance(observer,rgb,proposal,matching);Image.fromarray(sam.astype(np.uint8)*255).save(folder/'sam_masks'/f'instance_{index+1:02d}.png')
            supported=sam&proposal
            if np.count_nonzero(supported&proposal)>.6*np.count_nonzero(proposal):mask=supported;mask_source='SAM + RGB-D support'
            else:mask=proposal;mask_source='RGB-D connected foreground; SAM incomplete'
        except Exception as exc:
            mask=proposal;seg={'error':str(exc)};mask_source='RGB-D connected foreground; SAM failed'
        pose_points=points
        if check_cancel:check_cancel()
        points=cloud[mask]
        if best is None:
            identifier=f'unknown_{index+1:02d}';xy=points[:,:2];hull=ConvexHull(xy);polygon=xy[hull.vertices]
            lo=points.min(axis=0);hi=points.max(axis=0)
            item={'id':identifier,'name':'unknown','translation_xy_m':((lo[:2]+hi[:2])/2).tolist(),'yaw_rad':0.,
                'footprint_xy_m':[polygon.tolist()],'traversals':[],'source':'observed_unknown',
                'observed_box_m':{'size':[float(hi[0]-lo[0]+.006),float(hi[1]-lo[1]+.006),float(hi[2]+.002)],'center_z':float((hi[2]+.002)/2)}}
            result['rejected_instances'].append({'id':identifier,'reason':'No known template fit met residual/coverage criteria'})
        else:
            name=best['name'];counts[name]=counts.get(name,0)+1;identifier=f'{name}_{counts[name]:02d}'
            item=make_observed_object(identifier,name,best['pose'],prior['components'][name]['parameters'],result['targets']['ball']['geometry']['radius_m'])
            item['fit_surface_rms_m']=best['rms'];item['footprint_iou']=best['iou']
        item['pose_points_source']='RGB-D metric instance; SAM validates/refines the exported mask'
        item['proposal_index']=index+1;item['raw_sam_mask_file']=f'sam_masks/instance_{index+1:02d}.png'
        item['text_detection']=matching
        item['segmentation']=seg;item['mask_source']=mask_source
        item['fit_candidates']=[{'name':f['name'],'rms_m':f['rms'],'iou':f['iou']} for f in fits]
        masks[identifier]=mask;result['objects'].append(item)
        print('V6_RECOGNIZED '+json.dumps({k:v for k,v in item.items() if k in ['id','name','translation_xy_m','yaw_rad','fit_surface_rms_m','footprint_iou']}),flush=True)
    if check_cancel:check_cancel()
    result['route']=search_route(result['targets']['ball']['position_world_m'],result['targets']['hole']['position_world_m'],result['objects'],result['targets']['ball']['geometry']['radius_m'])
    result['route']['gate_timing_planned']=False
    result['status']='OK' if result['route']['status']=='OK' else 'NO_ROUTE'
    if result['status']=='OK':result['aim']=result['route']['aim']
    result['scene']={'objects':result['objects'],'geometry_priors':prior}
    result['inference_seconds']=time.perf_counter()-start
    draw_debug(result,masks,rgb,frames,folder)
    poses={}
    for obj in result['objects']:
        yaw=obj['yaw_rad'];world=np.eye(4);world[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]];world[:2,3]=obj['translation_xy_m']
        poses[obj['id']]={'type':obj['name'],'T_WO':world.tolist(),'T_CO':frames.transform_pose(world,'world','camera').tolist(),
            'T_BO':frames.transform_pose(world,'world','base').tolist(),'position_world_m':[ *obj['translation_xy_m'],0.],
            'yaw_rad':yaw,'yaw_observable':obj.get('yaw_observable',False)}
    (folder/'poses.json').write_text(json.dumps(poses,indent=2)+'\n')
    (folder/'ports.json').write_text(json.dumps({o['id']:o['traversals'] for o in result['objects']},indent=2)+'\n')
    (folder/'route.json').write_text(json.dumps(result['route'],indent=2)+'\n')
    (folder/'objects.json').write_text(json.dumps(result['objects'],indent=2)+'\n')
    (folder/'perception.json').write_text(json.dumps(result,indent=2)+'\n')
    print('V6_OBSERVATION_DONE '+json.dumps({'status':result['status'],'objects':len(result['objects']),'route':[t['object_id'] for t in result['route']['components']],'seconds':result['inference_seconds']}),flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    print('V6_WORKER_START '+str(args.input),flush=True)
    try:observe(args.input,args.device)
    except Exception as exc:
        (args.input/'perception_failure.json').write_text(json.dumps({'status':'FAILED','error':str(exc)},indent=2));traceback.print_exc();raise
