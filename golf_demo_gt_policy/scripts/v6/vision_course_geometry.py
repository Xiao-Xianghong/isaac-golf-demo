"""RGB-D geometry only: known templates -> SE(2) pose, ports, observed occupancy."""
import math
import cv2
import numpy as np
from scipy.optimize import least_squares
from golf_demo_gt_policy.scripts.v6.court_layout import model,rotation,directed_ports

ROUTE_TYPES=('arc_barrier','raised_curve','arch_bridge','wave_ramp','lift_gate')

def box_sdf(p,center,half):
    q=np.abs(p-np.asarray(center))-np.asarray(half)
    return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)

def sector_sdf(xy,radius,width,angle):
    q=xy-np.array([0.,radius]);r=np.linalg.norm(q,axis=1)
    theta=np.arctan2(q[:,0],-q[:,1]);theta=np.where(theta<-.5,theta+2*np.pi,theta)
    a=np.clip(theta,0,angle);unit=np.column_stack([np.sin(a),-np.cos(a)])
    lower=radius-width/2;upper=radius+width/2
    d=np.minimum(np.linalg.norm(q-lower*unit,axis=1),np.linalg.norm(q-upper*unit,axis=1))
    for t in [0.,angle]:
        u=np.array([np.sin(t),-np.cos(t)]);rr=np.clip(q@u,lower,upper)
        d=np.minimum(d,np.linalg.norm(q-rr[:,None]*u,axis=1))
    inside=(r>=lower)&(r<=upper)&(theta>=0)&(theta<=angle)
    return np.where(inside,-d,d),np.clip(theta/angle,0,1)

def extrude_sdf(xy_distance,z,low,high):
    zd=np.maximum(low-z,z-high);q=np.column_stack([xy_distance,zd])
    return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0)

def shape_sdf(name,p,points):
    x,y,z=points.T
    if name=='lift_gate':
        from golf_demo_court.scripts.lift_gate import frame_boxes
        surfaces=[box_sdf(points,center,np.asarray(size)/2) for _,center,size in frame_boxes(p)]
        bottom=p['closed_gap_m']+p.get('_observed_lift_m',p['lift_m']/2)
        surfaces.append(box_sdf(points,[0,0,bottom+p['door_height_m']/2],
            [p['door_thickness_m']/2,(p['width_m']-.002)/2,p['door_height_m']/2]))
        return np.min(surfaces,axis=0)
    if name=='cube_obstacle':return box_sdf(points,[0,0,p['side_m']/2],[p['side_m']/2]*3)
    if name=='rebound_barrier':return box_sdf(points,[0,0,p['height_m']/2],[p['length_m']/2,p['thickness_m']/2,p['height_m']/2])
    if name=='cylinder_obstacle':return extrude_sdf(np.linalg.norm(points[:,:2],axis=1)-p['radius_m'],z,0,p['height_m'])
    if name in ('arc_barrier','raised_curve'):
        a=math.radians(p['angle_deg']);r=p['radius_m']
        width=p['wall_thickness_m'] if name=='arc_barrier' else p['lane_width_m']
        d,t=sector_sdf(points[:,:2],r,width,a)
        if name=='arc_barrier':return extrude_sdf(d,z,0,p['height_m'])
        h=p['rise_m']*np.sin(np.pi*t)**2
        values=[extrude_sdf(d,z,-.008,h)]
        for sign in [-1,1]:
            radial=r+sign*(width/2+p['rail_thickness_m']/2)
            # Sector origin stays at the common curve center.
            shifted=points[:,:2]+[0,radial-r]
            sd,_=sector_sdf(shifted,radial,p['rail_thickness_m'],a)
            values.append(extrude_sdf(sd,z,-.035,h+p['rail_height_m']))
        return np.min(values,axis=0)
    u=np.clip(x/p['length_m']+.5,0,1);frequency=1 if name=='arch_bridge' else 2
    h=p['rise_m']*np.sin(frequency*np.pi*u)**2
    if name=='wave_ramp':h=h*np.where(u>.5,p['second_peak_height_ratio'],1.)
    values=[]
    xy=np.column_stack([x,y,np.zeros(len(x))])
    # Planar rectangle distance, then extrude by the measured height profile.
    def rect(cy,width):
        d=np.abs(points[:,:2]-[0,cy])-[p['length_m']/2,width/2]
        return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(axis=1),0)
    bottom=h-p.get('deck_thickness_m',.008) if name=='arch_bridge' else -.008
    values.append(extrude_sdf(rect(0,p['width_m']),z,bottom,h))
    for sign in [-1,1]:
        cy=sign*(p['width_m']/2+p['rail_thickness_m']/2)
        values.append(extrude_sdf(rect(cy,p['rail_thickness_m']),z,h-p.get('deck_thickness_m',.008),h+p['rail_height_m']))
    return np.min(values,axis=0)

def height_of(name,p):
    if name=='lift_gate':return p['clear_height_m']+p['post_thickness_m']
    return p.get('height_m',p.get('side_m',p.get('rise_m',0)+p.get('rail_height_m',0)))

def world_cloud(depth,frames):
    v,u=np.indices(depth.shape)
    clean=np.where(np.isfinite(depth)&(depth>0),depth,0.)
    points=frames.backproject(np.column_stack([u.ravel()+.5,v.ravel()+.5]),clean.ravel())
    return frames.transform_points(points,'camera','world').reshape(*depth.shape,3)

def foreground_instances(cloud,depth,prior,ball,check_cancel=None):
    low,high=np.asarray(prior['field_bounds_xy']);maxheight=max(height_of(n,c['parameters']) for n,c in prior['components'].items())
    valid=np.isfinite(depth)&(depth>0)&np.all(np.isfinite(cloud),axis=2)
    valid&=(cloud[:,:,2]>.0008)&(cloud[:,:,2]<maxheight+.015)
    valid&=np.all(cloud[:,:,:2]>low,axis=2)&np.all(cloud[:,:,:2]<high,axis=2)
    valid&=np.linalg.norm(cloud[:,:,:2]-ball[:2],axis=2)>prior['ball_radius_m']*1.4
    closed=cv2.morphologyEx(valid.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(closed,8)
    instances=[]
    for label in range(1,count):
        mask=(labels==label)&valid;points=cloud[mask]
        if len(points)<35:continue
        span=np.ptp(points[:,:2],axis=0)
        if max(span)<.015:continue
        instances.append((mask,points))
    # A raised leaf is physically separated from its frame. Group it from an
    # observed frame pose, rather than treating it as an unrelated obstacle.
    if 'lift_gate' in prior['components']:
        p=prior['components']['lift_gate']['parameters']
        tall=valid&(cloud[:,:,2]>p['clear_height_m']*.65)
        tall=cv2.morphologyEx(tall.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,labels,_,_=cv2.connectedComponentsWithStats(tall,8)
        gate_prior=dict(prior,components={'lift_gate':prior['components']['lift_gate']})
        grouped=[];claimed=np.zeros_like(valid)
        for label in range(1,count):
            observed=(labels==label)&valid
            if np.count_nonzero(observed)<35:continue
            fit,_=fit_instance(cloud[observed],gate_prior,check_cancel=check_cancel)
            if fit is None:continue
            pose=fit['pose'];v,u=np.nonzero(valid&~claimed)
            local=(cloud[v,u,:2]-pose[:2])@rotation(pose[2])
            inside=(np.abs(local[:,0])<p['depth_m']/2+.002)&(np.abs(local[:,1])<p['width_m']/2+p['post_thickness_m']+.002)
            mask=np.zeros_like(valid);mask[v[inside],u[inside]]=True
            if np.count_nonzero(mask)<35:continue
            grouped.append((mask,cloud[mask]));claimed|=mask
        if grouped:
            remaining=[]
            for mask,points in instances:
                mask=mask&~claimed
                if np.count_nonzero(mask)>=35:remaining.append((mask,cloud[mask]))
            instances=grouped+remaining
    return valid,instances

def footprint_iou(name,p,pose,points,ball_radius):
    poly=model(name,p,ball_radius)['footprint']@rotation(pose[2]).T+pose[:2]
    lo=np.minimum(poly.min(axis=(0,1)),points[:,:2].min(axis=0))-.008
    hi=np.maximum(poly.max(axis=(0,1)),points[:,:2].max(axis=0))+.008
    scale=.002;size=np.maximum(3,np.ceil((hi-lo)/scale).astype(int)+1)
    if max(size)>600:return 0.
    observed=np.zeros((size[1],size[0]),np.uint8);uv=np.rint((points[:,:2]-lo)/scale).astype(int)
    observed[uv[:,1],uv[:,0]]=1;observed=cv2.dilate(observed,np.ones((3,3),np.uint8))
    predicted=np.zeros_like(observed)
    for face in poly:cv2.fillConvexPoly(predicted,np.rint((face-lo)/scale).astype(np.int32),1)
    return float(np.count_nonzero(observed&predicted)/max(1,np.count_nonzero(observed|predicted)))

def fit_instance(points,prior,check_cancel=None):
    coarse=points[np.linspace(0,len(points)-1,min(300,len(points))).astype(int)]
    full=points[np.linspace(0,len(points)-1,min(2500,len(points))).astype(int)]
    center=(np.quantile(points[:,:2],.01,axis=0)+np.quantile(points[:,:2],.99,axis=0))/2
    observed_height=float(np.quantile(points[:,2],.99));fits=[]
    covariance=np.cov(points[:,:2].T);_,vectors=np.linalg.eigh(covariance)
    principal=math.atan2(vectors[1,-1],vectors[0,-1])
    for name,entry in prior['components'].items():
        if check_cancel:check_cancel()
        p=entry['parameters'];height=height_of(name,p)
        if abs(height-observed_height)>.012:continue
        footprint=model(name,p,prior['ball_radius_m'])['footprint'];local_center=(footprint.min(axis=(0,1))+footprint.max(axis=(0,1)))/2
        if name=='cylinder_obstacle':angles=[0.]
        elif name in ('arch_bridge','wave_ramp','rebound_barrier','cube_obstacle','lift_gate'):angles=[principal+i*np.pi/2 for i in range(4)]
        else:angles=np.arange(16)*2*np.pi/16
        best=None
        def residual(pose,pts):
            local=pts.copy();local[:,:2]=(pts[:,:2]-pose[:2])@rotation(pose[2])
            params=dict(p,_observed_lift_m=pose[3]) if name=='lift_gate' else p
            return shape_sdf(name,params,local)
        for angle in angles:
            if check_cancel:check_cancel()
            guess=np.r_[center-rotation(angle)@local_center,angle]
            lower=np.r_[guess[:2]-.10,angle-.65];upper=np.r_[guess[:2]+.10,angle+.65]
            if name=='lift_gate':
                guess=np.r_[guess,p['lift_m']/2];lower=np.r_[lower,0.];upper=np.r_[upper,p['lift_m']]
            result=least_squares(lambda pose:residual(pose,coarse),guess,max_nfev=45,loss='soft_l1',f_scale=.002,
                bounds=(lower,upper))
            rms=float(np.sqrt(np.mean(np.minimum(np.abs(result.fun),.025)**2)))
            if best is None or rms<best[0]:best=(rms,result.x)
        if best is None:continue
        bounds=([-np.inf]*3+[0.],[np.inf]*3+[p['lift_m']]) if name=='lift_gate' else (-np.inf,np.inf)
        result=least_squares(lambda pose:residual(pose,full),best[1],max_nfev=60,loss='soft_l1',f_scale=.001,bounds=bounds)
        rms=float(np.sqrt(np.mean(np.minimum(np.abs(result.fun),.025)**2)))
        if rms>.0008:
            # Piecewise deck/rail distance has local minima; fit additional
            # nearby SE(2) starts rather than accepting one poor branch.
            rng=np.random.default_rng(31)
            for delta in rng.uniform([-.012,-.012,-.12],[.012,.012,.12],size=(8,3)):
                if check_cancel:check_cancel()
                if name=='lift_gate':delta=np.r_[delta,rng.uniform(-p['lift_m']/2,p['lift_m']/2)]
                guess=np.clip(result.x+delta,bounds[0],bounds[1])
                trial=least_squares(lambda pose:residual(pose,full),guess,max_nfev=90,loss='soft_l1',f_scale=.001,bounds=bounds)
                error=float(np.sqrt(np.mean(np.minimum(np.abs(trial.fun),.025)**2)))
                if error<rms:result=trial;rms=error
                if rms<.0001:break
        iou=footprint_iou(name,p,result.x,full,prior['ball_radius_m'])
        fits.append({'name':name,'pose':result.x,'rms':rms,'iou':iou,'loss':rms+.006*(1-iou)})
    if not fits:return None,[]
    fits.sort(key=lambda x:x['loss']);best=fits[0]
    if best['rms']>.004 or best['iou']<.25:return None,fits
    return best,fits

def separate_instances(cloud,instances,prior,check_cancel=None):
    """Keep complete image components; split only geometrically inconsistent merges."""
    results=[]
    for region,(mask,points) in enumerate(instances,1):
        print(f'V6_FIT_REGION {region}/{len(instances)}',flush=True)
        best,fits=fit_instance(points,prior,check_cancel=check_cancel)
        if best is not None:
            results.append((mask,points,best,fits));continue
        low,high=np.array(prior['field_bounds_xy']);resolution=.0025
        size=np.ceil((high-low)/resolution).astype(int)+1
        v,u=np.nonzero(mask);xy=np.floor((cloud[v,u,:2]-low)/resolution).astype(int)
        grid=np.zeros((size[1],size[0]),np.uint8);grid[xy[:,1],xy[:,0]]=1
        closed=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,labels,_,_=cv2.connectedComponentsWithStats(closed,8)
        pixel_labels=np.zeros(mask.shape,np.int32);pixel_labels[v,u]=labels[xy[:,1],xy[:,0]]
        order=sorted(np.unique(pixel_labels[mask]),key=lambda n:np.count_nonzero(pixel_labels==n),reverse=True)
        remaining=mask.copy();parts=0
        for label in order:
            fragment=remaining&(pixel_labels==label)
            if np.count_nonzero(fragment)<80:continue
            candidate,alternatives=fit_instance(cloud[fragment],prior,check_cancel=check_cancel)
            if candidate is None:continue
            pose=candidate['pose'];pts=cloud[remaining].copy();pts[:,:2]=(pts[:,:2]-pose[:2])@rotation(pose[2])
            params=prior['components'][candidate['name']]['parameters']
            if candidate['name']=='lift_gate':params=dict(params,_observed_lift_m=pose[3])
            distance=shape_sdf(candidate['name'],params,pts)
            rv,ru=np.nonzero(remaining);assigned=np.zeros(mask.shape,bool)
            keep=np.abs(distance)<.002;assigned[rv[keep],ru[keep]]=True
            if np.count_nonzero(assigned)<80:continue
            # Refine on all matching points, then keep the full observed instance.
            refined,refined_fits=fit_instance(cloud[assigned],prior,check_cancel=check_cancel)
            if refined is not None:candidate=refined;alternatives=refined_fits
            results.append((assigned,cloud[assigned],candidate,alternatives));remaining&=~assigned;parts+=1
        if np.count_nonzero(remaining)>=35:
            candidate,alternatives=fit_instance(cloud[remaining],prior,check_cancel=check_cancel)
            results.append((remaining,cloud[remaining],candidate,alternatives))
        print(f'V6_SPLIT merged region into {parts} fitted parts; residual pixels={np.count_nonzero(remaining)}',flush=True)
    return results


def make_observed_object(identifier,name,pose,parameters,ball_radius):
    yaw=0. if name=='cylinder_obstacle' else float((pose[2]+np.pi)%(2*np.pi)-np.pi);rot=rotation(yaw);xy=np.asarray(pose[:2]);m=model(name,parameters,ball_radius)
    item={'id':identifier,'name':name,'translation_xy_m':xy.tolist(),'yaw_rad':yaw,'source':'rgbd_template_fit','yaw_observable':name!='cylinder_obstacle',
        'footprint_xy_m':(m['footprint']@rot.T+xy).tolist(),'traversals':[]}
    if name=='lift_gate':
        item['observed_lift_m']=float(pose[3])
        item['observed_bottom_gap_m']=float(parameters['closed_gap_m']+pose[3])
        item['observed_open']=item['observed_bottom_gap_m']>2*ball_radius+.001
        item['temporal_clearance_not_planned']=True
    if name in ROUTE_TYPES:
        for reverse in ([False] if name=='wave_ramp' else [False,True]):
            pin,pout,tin,tout,path=directed_ports(m,reverse)
            item['traversals'].append({'reverse':reverse,'entry_xy_m':(rot@pin+xy).tolist(),'exit_xy_m':(rot@pout+xy).tolist(),
                'entry_direction_xy':(rot@tin).tolist(),'exit_direction_xy':(rot@tout).tolist(),'path_xy_m':(path@rot.T+xy).tolist()})
    return item
