"""Text-prompted RGB-D observation: Grounding DINO -> SAM 2 -> geometry.

No USD, object poses, instance IDs or environment IK seeds are inputs.
Known ground plane is world Z=0; ball and opening radii are fitted, not read.
"""
from pathlib import Path
import sys, time

import cv2
import numpy as np
from scipy.optimize import least_squares

from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames


def fit_ball(mask, depth, frames):
    inner = cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    v,u = np.nonzero(inner & np.isfinite(depth) & (depth>0))
    if len(u)<40:
        raise RuntimeError('Insufficient valid ball depth')
    # Array element [v,u] measures the ray through raster position (u+.5,v+.5).
    points_c = frames.backproject(np.column_stack([u+.5,v+.5]),depth[v,u])
    points_w = frames.transform_points(points_c,'camera','world')
    points_w = points_w[points_w[:,2]>.005]
    if len(points_w)<40:
        raise RuntimeError('Insufficient ball surface points above the ground plane')
    a = np.column_stack([2*points_w,np.ones(len(points_w))])
    b = np.sum(points_w*points_w,axis=1)
    solution = np.linalg.lstsq(a,b,rcond=None)[0]
    center = solution[:3]
    radius = np.sqrt(max(1e-6,solution[3]+center@center))
    def residual(x):
        surface = np.linalg.norm(points_w-x[:3],axis=1)-x[3]
        # The observed ball is at rest on the known Z=0 ground plane.
        return np.r_[surface,np.sqrt(len(points_w))*(x[2]-x[3])]
    fitted = least_squares(residual,np.r_[center,radius],loss='soft_l1',f_scale=.001)
    center,radius = fitted.x[:3],float(fitted.x[3])
    rms = float(np.sqrt(np.mean((np.linalg.norm(points_w-center,axis=1)-radius)**2)))
    if not (.02<radius<.15 and rms<.005 and abs(center[2]-radius)<.005):
        raise RuntimeError(f'Ball sphere fit rejected: radius={radius}, rms={rms}, center={center}')
    return center,{'fitted_radius_m':radius,'surface_rms_m':rms,'depth_points':len(points_w)}


def fit_hole(mask, frames):
    contours, _ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    boundary = max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)+.5
    rays_c = frames.backproject(boundary,np.ones(len(boundary)))
    wc = frames.matrix('camera','world')
    rays_w = rays_c@wc[:3,:3].T
    scale = -wc[2,3]/rays_w[:,2]
    points = wc[:3,3]+scale[:,None]*rays_w
    xy=points[:,:2]
    a=np.column_stack([2*xy,np.ones(len(xy))]);b=np.sum(xy*xy,axis=1)
    solution=np.linalg.lstsq(a,b,rcond=None)[0]
    center=solution[:2];radius=np.sqrt(max(1e-6,solution[2]+center@center))
    fit=least_squares(lambda x:np.linalg.norm(xy-x[:2],axis=1)-x[2],
        np.r_[center,radius],loss='soft_l1',f_scale=.003)
    center,radius=fit.x[:2],float(fit.x[2])
    rms=float(np.sqrt(np.mean((np.linalg.norm(xy-center,axis=1)-radius)**2)))
    if not (.04<radius<.3 and rms<.02):
        raise RuntimeError(f'Hole rim fit rejected: radius={radius}, rms={rms}')
    return np.r_[center,0.],{'fitted_opening_radius_m':radius,'rim_rms_m':rms,
                           'rim_points':len(xy),'reference_plane_world_z_m':0.}


class GolfObserver:
    def __init__(self, device='cuda'):
        workspace=Path(__file__).resolve().parents[2]
        sys.path.insert(0,str(workspace/'third_party/sam2'))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from golf_demo_gt_policy.scripts.text_detector import TextDetector
        self.detector=TextDetector(device)
        self.torch=torch
        self.device=device
        self.predictor=SAM2ImagePredictor(build_sam2(
            'configs/sam2.1/sam2.1_hiera_t.yaml',
            str(workspace/'models/sam2.1_hiera_tiny.pt'),
            device=device,apply_postprocessing=False))

    def segment(self,rgb,candidate):
        h,w=rgb.shape[:2];x0,y0,x1,y1=candidate['box']
        cx,cy=candidate['point']
        # Image-derived crops retain detail for the small ball in the full image.
        half=max(96,int(max(x1-x0,y1-y0)*1.1))
        left,top=max(0,int(cx)-half),max(0,int(cy)-half)
        right,bottom=min(w,int(cx)+half),min(h,int(cy)+half)
        pad=4
        box=np.array([x0-left-pad,y0-top-pad,x1-left+pad,y1-top+pad],dtype=float)
        point=np.array([[cx-left,cy-top]],dtype=float)
        with self.torch.inference_mode(),self.torch.autocast(self.device,dtype=self.torch.bfloat16):
            self.predictor.set_image(rgb[top:bottom,left:right].copy())
            masks,scores,_=self.predictor.predict(
                point_coords=point,point_labels=np.array([1]),box=box,multimask_output=False)
        local=masks[0].astype(np.uint8)
        count,labels,stats,_=cv2.connectedComponentsWithStats(local,8)
        label=int(labels[int(round(point[0,1])),int(round(point[0,0]))])
        if label==0 or count<2:
            raise RuntimeError('SAM mask does not contain the image-derived prompt point')
        mask=np.zeros((h,w),dtype=bool)
        mask[top:bottom,left:right]=labels==label
        return mask,{'sam_score':float(scores[0]),'crop_box_xyxy':[left,top,right,bottom],
                     'prompt_box_xyxy':candidate['box'],'prompt_point_uv':candidate['point'],
                     'prompt_source':candidate['prompt_source'],
                     'text_prompt':candidate['text_prompt'],
                     'detector_score':candidate['detector_score'],
                     'detected_label':candidate['detected_label'],
                     'detector_proposals':candidate['proposals']}

    def observe(self,rgb,depth,calibration):
        start=time.perf_counter()
        candidates=self.detector.candidates(rgb)
        frames=CoordinateFrames(calibration)
        result={'model':'Grounding DINO Tiny + SAM 2.1 Hiera Tiny',
                'text_prompts':self.detector.config,
                'inputs':['RGB','text prompts','optical Z depth','camera/base calibration'],
                'known_prior':{'ground_plane_world_z_m':0.},'targets':{}}
        masks={}
        for name in ['ball','hole']:
            mask,segmentation=self.segment(rgb,candidates[name]);masks[name]=mask
            position,geometry=fit_ball(mask,depth,frames) if name=='ball' else fit_hole(mask,frames)
            camera=frames.transform_points(position,'world','camera')
            result['targets'][name]={
                'position_world_m':position.tolist(),
                'position_camera_optical_m':camera.tolist(),
                'position_robot_base_m':frames.transform_points(position,'world','base').tolist(),
                'center_pixel_uv':frames.project(camera).tolist(),
                'mask_area_px':int(mask.sum()),'segmentation':segmentation,'geometry':geometry}
        result['inference_seconds']=time.perf_counter()-start
        result['status']='OK'
        return result,masks


def save_observation(result,masks,rgb,output):
    import json
    from PIL import Image
    output.mkdir(parents=True,exist_ok=True)
    detections=rgb.copy()
    for name,target in result['targets'].items():
        s=target['segmentation']
        x0,y0,x1,y1=map(lambda x:int(round(x)),s['prompt_box_xyxy'])
        cv2.rectangle(detections,(x0,y0),(x1,y1),(255,80,0),2)
        cv2.putText(detections,f"{s['text_prompt']} {s['detector_score']:.3f}",
            (x0,max(20,y0-8)),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,80,0),2,cv2.LINE_AA)
    Image.fromarray(detections).save(output/'text_detection_overlay.png')
    overlay=rgb.copy()
    for name,color in [('ball',(0,180,255)),('hole',(255,0,180))]:
        mask=masks[name]
        overlay[mask]=(.6*overlay[mask]+.4*np.array(color)).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,color,2)
        u,v=map(int,np.rint(result['targets'][name]['center_pixel_uv']))
        cv2.circle(overlay,(u,v),5,(255,0,0),-1)
        cv2.circle(overlay,(u,v),6,(0,0,0),1)
        cv2.putText(overlay,name,(u+12,v-12),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(overlay,name,(u+12,v-12),cv2.FONT_HERSHEY_SIMPLEX,.65,color,1,cv2.LINE_AA)
        Image.fromarray(mask.astype(np.uint8)*255).save(output/(name+'_mask.png'))
    Image.fromarray(overlay).save(output/'segmentation_overlay.png')
    for name in ['ball','hole']:
        box=result['targets'][name]['segmentation']['crop_box_xyxy']
        Image.fromarray(overlay).crop(tuple(box)).save(output/(name+'_crop.png'))
    (output/'perception.json').write_text(json.dumps(result,indent=2))
