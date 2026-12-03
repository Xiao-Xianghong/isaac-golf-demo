"""Small-budget analytic geometry completion from observed point clouds.
Known dimensions only; no CAD asset loading, environment poses, roles or object counts.
"""
import math,time
import numpy as np
from scipy.optimize import least_squares
from golf_demo_gt_policy.scripts.v9.court_layout import model,rotation,overlap
from golf_demo_gt_policy.scripts.v6.vision_course_geometry import shape_sdf,make_observed_object


def dimensions(root, filename='court_components_v9.json'):
    import json
    config=json.loads((root/'config'/filename).read_text())
    allowed=('radius_m','angle_deg','wall_thickness_m','height_m','length_m','rise_m','rail_height_m',
             'lane_width_m','rail_thickness_m','width_m','deck_thickness_m','second_peak_height_ratio',
             'thickness_m','side_m','depth_m','post_thickness_m','clear_height_m','door_height_m','door_thickness_m','closed_gap_m','lift_m')
    return {name:{'parameters':{k:v for k,v in entry['parameters'].items() if k in allowed}}
            for name,entry in config['components'].items()}


def reconstruct(cloud,valid,instances,prior,frames,depth,check_cancel=None):
    start=time.perf_counter();stats={'fits':0,'refinements':0};radius=prior['ball_radius_m']
    components=prior['components'];points=cloud[valid];v,u=np.nonzero(valid)
    from golf_demo_gt_policy.scripts.court_geometry import make_modules
    modules=make_modules({name:entry['parameters'] for name,entry in components.items()})
    surface_samples={}
    for name,parts in modules.items():
        vertices=np.concatenate([np.asarray(solid[0]) for _,solid,_ in parts])
        surface_samples[name]=vertices[np.linspace(0,len(vertices)-1,180).astype(int)]
    proposals=[]
    def checkpoint():
        if check_cancel:check_cancel()
    from scipy.ndimage import minimum_filter
    nearest_depth=minimum_filter(np.where(np.isfinite(depth)&(depth>0),depth,np.inf),size=3)
    def residual(name,p,pose,pts,visibility=False):
        q=pts.copy();q[:,:2]=(pts[:,:2]-pose[:2])@rotation(pose[2])
        positive=shape_sdf(name,p,q)
        if not visibility or name not in surface_samples:return positive
        world=surface_samples[name].copy();world[:,:2]=world[:,:2]@rotation(pose[2]).T+pose[:2]
        camera=frames.transform_points(world,'world','camera');uv=frames.project(camera)
        uv=np.rint(uv).astype(int);inside=(uv[:,0]>=0)&(uv[:,0]<depth.shape[1])&(uv[:,1]>=0)&(uv[:,1]<depth.shape[0])
        observed=np.zeros(len(uv));observed[inside]=nearest_depth[uv[inside,1],uv[inside,0]]
        visible=inside&np.isfinite(observed)&(observed>0)
        # A missing surface behind an occluder is valid. A predicted surface
        # in front of observed empty space contradicts this same RGB-D frame.
        negative=np.where(visible,np.maximum(observed-camera[:,2]-.002,0.),0.)
        return np.r_[positive,negative]
    # Separate tall frame already measured by the cloud stage.
    for mask,_,_,_ in instances:
        pts=cloud[mask];height=float(np.quantile(pts[:,2],.99))
        if height>.09 or len(pts)<60:continue
        sample=pts[np.linspace(0,len(pts)-1,min(360,len(pts))).astype(int)]
        center=(np.quantile(pts[:,:2],.01,axis=0)+np.quantile(pts[:,:2],.99,axis=0))/2
        _,vectors=np.linalg.eigh(np.cov(pts[:,:2].T));principal=math.atan2(vectors[1,-1],vectors[0,-1])
        families=['arc_barrier'] if height<.032 else ['arch_bridge','wave_ramp','raised_curve'] if height<.054 else ['rebound_barrier','cylinder_obstacle','cube_obstacle']
        for name in families:
            p=components[name]['parameters'];geometry=model(name,p,radius)
            if name=='cylinder_obstacle':angles=[0.]
            elif name in ('arc_barrier','raised_curve'):
                a=math.radians(p['angle_deg']);angles=[principal-a/2,principal-a/2+np.pi]
            else:angles=[principal,principal+np.pi]
            for angle in angles:
                checkpoint()
                footprint=geometry['footprint']@rotation(angle).T
                local_mid=(footprint.min(axis=(0,1))+footprint.max(axis=(0,1)))/2
                guess=np.r_[center-local_mid,angle]
                guesses=[guess]
                if name in ('arch_bridge','wave_ramp'):
                    axis=np.array([math.cos(angle),math.sin(angle)])
                    extent=float(np.ptp(pts[:,:2]@axis))
                    if extent<.85*p['length_m']:
                        offset=axis*(p['length_m']-extent)/2
                        guesses=[guess+np.r_[offset,0.],guess-np.r_[offset,0.]]
                if name=='arc_barrier':
                    from golf_demo_gt_policy.scripts.v9.cloud_ports import fit_circle
                    circle,_=fit_circle(pts[:,:2]);q=pts[:,:2]-circle
                    angles0=np.sort(np.arctan2(q[:,1],q[:,0]));gaps=np.diff(np.r_[angles0,angles0[0]+2*np.pi])
                    begin=angles0[(np.argmax(gaps)+1)%len(angles0)];yaw=begin+np.pi/2
                    guesses.append(np.r_[circle-rotation(yaw)@np.array([0.,p['radius_m']]),yaw])
                results=[]
                for initial in guesses:
                    lower=initial+[-.12,-.12,-.40];upper=initial+[.12,.12,.40]
                    stats['fits']+=1
                    trial=least_squares(lambda x:residual(name,p,x,sample),initial,bounds=(lower,upper),
                                  max_nfev=28,loss='soft_l1',f_scale=.0015,ftol=1e-5,xtol=1e-5,gtol=1e-5)
                    results.append(trial)
                fit=min(results,key=lambda x:float(np.mean(np.minimum(abs(x.fun),.012)**2)))
                # Keep the following common acceptance/gathering path.
                errors=np.abs(fit.fun);fraction=float(np.mean(errors<.0025))
                if fraction<.70:continue
                pose=fit.x;poly=geometry['footprint']@rotation(pose[2]).T+pose[:2]
                lo=poly.min(axis=(0,1))-.004;hi=poly.max(axis=(0,1))+.004
                near=np.all(points[:,:2]>lo,axis=1)&np.all(points[:,:2]<hi,axis=1)
                indices=np.flatnonzero(near);error=np.abs(residual(name,p,pose,points[near]))
                indices=indices[error[:len(indices)]<.002]
                if len(indices)<150:continue
                proposals.append({'name':name,'pose':pose,'indices':indices,'footprint':poly,
                                  'seed_fraction':fraction,'error':float(np.median(errors))})
    # High-support proposals explain complete objects before their isolated rails.
    proposals.sort(key=lambda p:len(p['indices']),reverse=True)
    chosen=[];used=np.zeros(len(points),bool)
    for proposal in proposals:
        checkpoint();indices=proposal['indices'];fresh=indices[~used[indices]]
        if len(fresh)<max(150,.45*len(indices)):continue
        if any(overlap(proposal['footprint'],old['footprint']) for old in chosen):continue
        name=proposal['name'];p=components[name]['parameters'];pose=proposal['pose']
        poly=proposal['footprint'];lo=poly.min(axis=(0,1))-.012;hi=poly.max(axis=(0,1))+.012
        near=np.all(points[:,:2]>lo,axis=1)&np.all(points[:,:2]<hi,axis=1)
        pool=points[near];pool=pool[np.abs(residual(name,p,pose,pool))[:len(pool)]<.012]
        sample=pool[np.linspace(0,len(pool)-1,min(1600,len(pool))).astype(int)]
        stats['refinements']+=1
        fit=least_squares(lambda x:residual(name,p,x,sample,True),pose,bounds=(pose+[-.012,-.012,-.10],pose+[.012,.012,.10]),
                          max_nfev=25,loss='soft_l1',f_scale=.001,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        if float(np.sqrt(np.mean(fit.fun**2)))>.00025:
            if name=='raised_curve':
                mid=math.radians(p['angle_deg'])/2
                normal=rotation(pose[2])@np.array([math.sin(mid),-math.cos(mid)])
            else:normal=rotation(pose[2])[:,1]
            for sign in (-1,1):
                initial=pose+np.r_[normal*.008*sign,0.]
                stats['refinements']+=1
                trial=least_squares(lambda x:residual(name,p,x,sample,True),initial,
                    bounds=(initial+[-.012,-.012,-.10],initial+[.012,.012,.10]),max_nfev=30,
                    loss='soft_l1',f_scale=.001,ftol=1e-7,xtol=1e-7,gtol=1e-7)
                if np.mean(trial.fun**2)<np.mean(fit.fun**2):fit=trial
        pose=fit.x;geometry=model(name,p,radius);poly=geometry['footprint']@rotation(pose[2]).T+pose[:2]
        proposal.update(pose=pose,footprint=poly);chosen.append(proposal);used[indices]=True
    output=[]
    for index,proposal in enumerate(chosen,1):
        identifier=f'object_{index:02d}';name=proposal['name'];p=components[name]['parameters'];pose=proposal['pose']
        item=make_observed_object(identifier,name,pose,p,radius)
        # Execution uses measured occupancy rather than querying the stage.
        poly=proposal['footprint'];lo_xy=poly.min(axis=(0,1))-.003;hi_xy=poly.max(axis=(0,1))+.003
        near=np.all(points[:,:2]>lo_xy,axis=1)&np.all(points[:,:2]<hi_xy,axis=1)
        indices=np.flatnonzero(near);indices=indices[np.abs(residual(name,p,pose,points[near]))[:len(indices)]<.002]
        pts=points[indices];lo=pts[:,:2].min(axis=0);hi=pts[:,:2].max(axis=0);height=float(pts[:,2].max())
        # World-aligned conservative box is centered on actual observations.
        item['observed_box_m']={'size':[*map(float,hi-lo+.004),height+.003],'center_z':(height+.003)/2,
                                'center_xy':((lo+hi)/2).tolist()}
        item['geometry_pose_xy_m']=item['translation_xy_m'][:];item['geometry_pose_yaw_rad']=item['yaw_rad']
        item['translation_xy_m']=((lo+hi)/2).tolist();item['yaw_rad']=0.
        item['component_type']=name
        if name=='arc_barrier':item['name']='arc_wall'
        item['surface_fit_rms_m']=float(np.sqrt(np.mean(residual(name,p,pose,pts)**2)))
        item['source']='rgbd_bounded_analytic_geometry';item['geometry_completion']='known dimensions, bounded analytic surface fit'
        mask=np.zeros_like(valid);mask[v[indices],u[indices]]=True
        output.append((item,mask,pts))
    stats.update(seconds=time.perf_counter()-start,proposals=len(proposals),objects=len(output))
    return output,stats


def refine_first(item,traversal,points,ball,prior):
    """One fixed-type local refinement; visible points constrain an occluded mouth."""
    name=item['component_type'];p=prior['components'][name]['parameters']
    initial=np.r_[item['geometry_pose_xy_m'],item['geometry_pose_yaw_rad']]
    sample=points[np.linspace(0,len(points)-1,min(2000,len(points))).astype(int)]
    def error(pose):
        q=sample.copy();q[:,:2]=(sample[:,:2]-pose[:2])@rotation(pose[2])
        return shape_sdf(name,p,q)
    fit=least_squares(error,initial,bounds=(initial+[-.008,-.008,-.05],initial+[.008,.008,.05]),
                      max_nfev=35,loss='soft_l1',f_scale=.0005,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    rms=float(np.sqrt(np.mean(fit.fun**2)))
    if rms>.002:raise RuntimeError('First-component visible geometry residual exceeds 2mm')
    refined=make_observed_object(item['id'],name,fit.x,p,prior['ball_radius_m'])
    port=next(t for t in refined['traversals'] if t['reverse']==traversal['reverse'])
    point=np.array(port['entry_xy_m']);direction=np.array(port['entry_direction_xy'])
    delta=point-np.asarray(ball)[:2];delta/=np.linalg.norm(delta)
    angle=float(np.degrees(np.arccos(np.clip(delta@direction,-1,1))))
    if angle>5:raise RuntimeError(f'First entrance tangent differs from ball approach by {angle:.1f} degrees')
    return {'entry_xy_m':point.tolist(),'entry_direction_xy':direction.tolist(),
            'method':'bounded_first_component_refinement','roi_point_count':len(points),
            'surface_fit_rms_m':rms,'approach_angle_deg':angle,
            'coarse_entry_xy_m':traversal['entry_xy_m'],'coarse_direction_xy':traversal['entry_direction_xy']}
