"""Observed geometry -> rough ports, then one local entrance measurement.

No component library, CAD registration, object-pose optimizer or target GT.
"""
import math
import numpy as np
import cv2
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.signal import find_peaks
from skimage.morphology import skeletonize


def unit(v):
    return v/max(float(np.linalg.norm(v)),1e-12)


def world_cloud(depth,frames):
    v,u=np.indices(depth.shape);valid=np.isfinite(depth)&(depth>0)
    p=frames.backproject(np.column_stack([u.ravel()+.5,v.ravel()+.5]),np.where(valid,depth,0).ravel())
    return frames.transform_points(p,'camera','world').reshape(*depth.shape,3)


def metric_instances(cloud,depth,prior,ball,resolution=.0015):
    lo,hi=np.asarray(prior['field_bounds_xy']);r=prior['ball_radius_m']
    valid=np.isfinite(depth)&(depth>0)&np.all(np.isfinite(cloud),axis=2)
    valid&=(cloud[:,:,2]>.0008)&(cloud[:,:,2]<.30)
    valid&=np.all(cloud[:,:,:2]>lo,axis=2)&np.all(cloud[:,:,:2]<hi,axis=2)
    if ball is not None:
        valid&=np.linalg.norm(cloud[:,:,:2]-np.asarray(ball)[:2],axis=2)>1.4*r
    v,u=np.nonzero(valid);xy=np.rint((cloud[v,u,:2]-lo)/resolution).astype(int)
    size=np.ceil((hi-lo)/resolution).astype(int)+2
    result=[]
    if prior.get('scene_can_have_gate',False) or 'lift_gate' in prior.get('components',{}):
        # A tall frame touching a low ramp in the XY raster must not turn that
        # entire region into a gate. Extract its observed high footprint first.
        tall=cloud[v,u,2]>.09;high_grid=np.zeros((size[1],size[0]),np.uint8)
        high_grid[xy[tall,1],xy[tall,0]]=1
        high_grid=cv2.morphologyEx(high_grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,high_labels,_,_=cv2.connectedComponentsWithStats(high_grid,8)
        high_ids=high_labels[xy[tall,1],xy[tall,0]];used=np.zeros(len(v),bool)
        for label in np.unique(high_ids):
            if label==0:continue
            high_points=cloud[v[tall],u[tall]][high_ids==label]
            if len(high_points)<40:continue
            rect=cv2.minAreaRect(high_points[:,:2].astype(np.float32));center,dims,angle=rect
            if min(dims)<.006:continue
            a=math.radians(angle);axis=np.array([math.cos(a),math.sin(a)]);normal=np.array([-axis[1],axis[0]])
            delta=cloud[v,u,:2]-center
            take=(np.abs(delta@axis)<dims[0]/2+.001)&(np.abs(delta@normal)<dims[1]/2+.001)&~used
            mask=np.zeros_like(valid);mask[v[take],u[take]]=True
            result.append((mask,cloud[mask]));used|=take
        v=v[~used];u=u[~used];xy=xy[~used]
    grid=np.zeros((size[1],size[0]),np.uint8)
    grid[xy[:,1],xy[:,0]]=1
    # One-cell gaps from depth sampling, not a wide image-space closing.
    closed=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,_,_=cv2.connectedComponentsWithStats(closed,8)
    ids=labels[xy[:,1],xy[:,0]]
    for label in np.unique(ids):
        if label==0:continue
        take=ids==label
        if np.count_nonzero(take)<45:continue
        pts=cloud[v[take],u[take]]
        if max(np.ptp(pts[:,:2],axis=0))<.015:continue
        mask=np.zeros(valid.shape,bool);mask[v[take],u[take]]=True
        result.append((mask,pts))
    return valid,result


def raster(points,resolution=.0025,ball_radius=.021335):
    lo=points[:,:2].min(axis=0)-.06
    xy=np.rint((points[:,:2]-lo)/resolution).astype(int)
    size=xy.max(axis=0)+26;image=np.zeros((size[1],size[0]),np.uint8)
    image[xy[:,1],xy[:,0]]=1
    # Low deck ends/valleys merge with the ground in depth. Reconstruct the
    # rough strip between visible rails, at ball scale, before skeletonizing.
    kernel=int(np.ceil(2.6*ball_radius/resolution))|1
    image=cv2.morphologyEx(image,cv2.MORPH_CLOSE,np.ones((kernel,kernel),np.uint8))
    image=ndimage.binary_fill_holes(image).astype(np.uint8)
    return image,lo,resolution


def skeleton_path(image,lo,res):
    skeleton=skeletonize(image>0);v,u=np.nonzero(skeleton)
    if len(v)<3:return None
    index=np.full(image.shape,-1,int);index[v,u]=np.arange(len(v))
    rows=[];cols=[];cost=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        y=v+dy;x=u+dx;ok=(y>=0)&(y<image.shape[0])&(x>=0)&(x<image.shape[1])
        a=np.nonzero(ok)[0];b=index[y[ok],x[ok]];keep=b>=0;a=a[keep];b=b[keep]
        rows.extend(a);cols.extend(b);cost.extend([math.hypot(dx,dy)]*len(a))
        rows.extend(b);cols.extend(a);cost.extend([math.hypot(dx,dy)]*len(a))
    graph=csr_matrix((cost,(rows,cols)),shape=(len(v),len(v)))
    distances=dijkstra(graph,indices=0);finite=np.isfinite(distances)
    start=int(np.argmax(np.where(finite,distances,-1)))
    distances,previous=dijkstra(graph,indices=start,return_predecessors=True)
    end=int(np.argmax(np.where(np.isfinite(distances),distances,-1)))
    chain=[end]
    while chain[-1]!=start:
        item=int(previous[chain[-1]])
        if item<0:return None
        chain.append(item)
    chain=np.array(chain[::-1]);path=np.column_stack([u[chain],v[chain]])*res+lo
    if len(path)<5:return None
    path=ndimage.gaussian_filter1d(path,1.4,axis=0,mode='nearest')
    return path


def tangent(path,entry=True):
    p=path if entry else path[::-1]
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    keep=s<.04
    if keep.sum()<3:keep[:min(5,len(p))]=True
    coef=np.polynomial.polynomial.polyfit(s[keep],p[keep],2)
    t=unit(coef[1]);return t if entry else -t


def extend(path,image,lo,res):
    for entry in [True,False]:
        t=tangent(path,entry);direction=-t if entry else t
        origin=path[0] if entry else path[-1];last=origin.copy()
        for distance in np.arange(res/2,.07,res/2):
            p=origin+distance*direction;pixel=np.rint((p-lo)/res).astype(int)
            if np.any(pixel<0) or pixel[0]>=image.shape[1] or pixel[1]>=image.shape[0] or not image[pixel[1],pixel[0]]:break
            last=p
        if np.linalg.norm(last-origin)>res/4:
            path=np.vstack([last,path]) if entry else np.vstack([path,last])
    return path


def strips(path,width):
    delta=np.gradient(path,axis=0);t=delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-9)
    n=np.column_stack([-t[:,1],t[:,0]]);a=path+n*width/2;b=path-n*width/2
    return np.array([[a[i],a[i+1],b[i+1],b[i]] for i in range(len(path)-1) if np.linalg.norm(path[i+1]-path[i])>1e-5])


def fit_circle(points):
    """One centered linear primitive fit, stable at world-coordinate scale."""
    mean=points.mean(axis=0);q=points-mean
    solution=np.linalg.lstsq(np.column_stack([2*q,np.ones(len(q))]),np.sum(q*q,axis=1),rcond=None)[0]
    center=mean+solution[:2]
    return center,float(np.median(np.linalg.norm(points-center,axis=1)))


def strip_centerline(points,reference):
    # Short cross-sections preserve the observed channel shape. A straight
    # deck is measured as a line; a turning deck uses symmetric radial walls.
    xy=points[:,:2];center=xy.mean(axis=0)
    _,axes=np.linalg.eigh(np.cov(xy.T));t=axes[:,-1];n=np.array([-t[1],t[0]])
    along=(xy-center)@t;across=(xy-center)@n
    low,high=np.quantile(along,[.005,.995]);samples=[]
    edges=np.linspace(low,high,33)
    for a,b in zip(edges[:-1],edges[1:]):
        take=(along>=a)&(along<b)
        if take.sum()>=8:
            mid=(np.quantile(across[take],.02)+np.quantile(across[take],.98))/2
            samples.append(center+(a+b)/2*t+mid*n)
    samples=np.asarray(samples)
    if len(samples)<6:return reference
    u=(samples-center)@t;v=(samples-center)@n
    core=(u>low+.15*(high-low))&(u<high-.15*(high-low))
    coef=np.polynomial.polynomial.polyfit(u[core],v[core],2)
    # Curvature, rather than point scatter or skeleton caps, distinguishes
    # a circular turning channel from a straight bridge/wave deck.
    residual=abs(coef[2])*(high-low)**2/8
    if residual<.0025:
        # Straight deck: all observed points give stable longitudinal extent.
        direction=unit(t+coef[1]*n)
        origin=center+coef[0]*n
        along=(xy-origin)@direction
        low,high=np.quantile(along,[.001,.999]);path=origin+np.linspace(low,high,60)[:,None]*direction
    else:
        circle,radius=fit_circle(samples[core])
        # A few angular cross-sections refine the circle using both observed
        # walls symmetrically. Three linear solves, no CAD or pose optimizer.
        for _ in range(3):
            q=xy-circle;angles=(np.arctan2(q[:,1],q[:,0])-math.atan2(*(center-circle)[::-1])+np.pi)%(2*np.pi)-np.pi
            radial=np.linalg.norm(q,axis=1);lo,hi=np.quantile(angles,[.15,.85]);midpoints=[]
            for low,high in zip(np.linspace(lo,hi,25)[:-1],np.linspace(lo,hi,25)[1:]):
                take=(angles>=low)&(angles<high)
                if take.sum()<8:continue
                r=(np.quantile(radial[take],.02)+np.quantile(radial[take],.98))/2
                theta=(low+high)/2+math.atan2(*(center-circle)[::-1])
                midpoints.append(circle+r*np.array([math.cos(theta),math.sin(theta)]))
            if len(midpoints)<6:break
            circle,radius=fit_circle(np.array(midpoints))
        theta0=math.atan2(*(center-circle)[::-1]);q=xy-circle
        angles=(np.arctan2(q[:,1],q[:,0])-theta0+np.pi)%(2*np.pi)-np.pi
        low,high=np.quantile(angles,[.001,.999]);theta=np.linspace(low+theta0,high+theta0,60)
        path=circle+radius*np.column_stack([np.cos(theta),np.sin(theta)])
    if np.linalg.norm(path[0]-reference[0])>np.linalg.norm(path[-1]-reference[0]):path=path[::-1].copy()
    return path


def coarse_object(identifier,points,radius,detect_gate=True):
    xy=points[:,:2];lo=xy.min(axis=0);hi=xy.max(axis=0);center=(lo+hi)/2
    height=float(points[:,2].max())
    box={'size':[*map(float,hi-lo+.004),height+.003],'center_z':(height+.003)/2}
    hull=cv2.convexHull(xy.astype(np.float32)).reshape(-1,2).astype(float)
    item={'id':identifier,'name':'obstacle','translation_xy_m':center.tolist(),'yaw_rad':0.,
          'footprint_xy_m':[hull.tolist()],'traversals':[],'observed_box_m':box,
          'source':'observed_point_cloud','pose_kind':'coarse_occupancy_not_registered_pose'}
    covariance=np.cov(xy.T);_,vectors=np.linalg.eigh(covariance);axis=vectors[:,-1]
    # Gate/frame: tall planar structure, travel across its span.
    if detect_gate and height>.10:
        rect=cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32))).astype(float)
        edges=np.roll(rect,-1,axis=0)-rect;axis=unit(edges[np.argmax(np.linalg.norm(edges,axis=1))])
        direction=np.array([-axis[1],axis[0]]);along=xy@direction;across=xy@axis
        mid=(np.quantile(across,.01)+np.quantile(across,.99))/2
        p0=direction*np.quantile(along,.01)+axis*mid
        p1=direction*np.quantile(along,.99)+axis*mid
        path=np.linspace(p0,p1,12);item['name']='lift_gate';width=float(np.ptp(across))
        center_region=np.abs(across-np.median(across))<width*.25
        gap=float(np.min(points[center_region,2])) if center_region.any() else height
        item.update(observed_bottom_gap_m=gap,observed_open=gap>2*radius+.001,temporal_clearance_not_planned=True)
    else:
        image,origin,res=raster(points,ball_radius=radius);path=skeleton_path(image,origin,res)
        if path is None:return item
        length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
        distance=cv2.distanceTransform(image,cv2.DIST_L2,5)
        uv=np.rint((path-origin)/res).astype(int)
        widths=2*distance[uv[:,1],uv[:,0]]*res
        width=float(np.median(widths[len(widths)//5:max(len(widths)//5+1,4*len(widths)//5)]))
        if length<max(.07,2*width):return item
        path=extend(path,image,origin,res)
        steps=np.gradient(path,axis=0);directions=steps/np.maximum(np.linalg.norm(steps,axis=1)[:,None],1e-9)
        turn=np.cross(directions[:-1],directions[1:]).sum()
        if width<2*radius*.8:
            if abs(turn)<.30:
                item['name']='straight_wall';return item
            # One algebraic circle measurement of a curved wall, not a CAD
            # template/pose search. It avoids skeleton endpoint corner spurs.
            a=np.column_stack([2*xy,np.ones(len(xy))]);b=np.sum(xy*xy,axis=1)
            solution=np.linalg.lstsq(a,b,rcond=None)[0];circle=solution[:2]
            radial=np.linalg.norm(xy-circle,axis=1);angles=np.sort(np.arctan2(xy[:,1]-circle[1],xy[:,0]-circle[0]))
            gaps=np.diff(np.r_[angles,angles[0]+2*np.pi]);cut=angles[(np.argmax(gaps)+1)%len(angles)]
            ordered=(np.arctan2(xy[:,1]-circle[1],xy[:,0]-circle[0])-cut)%(2*np.pi)
            low,high=np.quantile(ordered,[.001,.999]);theta=np.linspace(cut+low,cut+high,70)
            inner=float(np.quantile(radial,.03));outer=float(np.quantile(radial,.97))
            wall_path=circle+(inner+outer)/2*np.column_stack([np.cos(theta),np.sin(theta)])
            path=circle+(inner-radius)*np.column_stack([np.cos(theta),np.sin(theta)])
            item['name']='arc_wall';item['observed_circle_center_xy']=circle.tolist()
            width=outer-inner
            footprint=strips(wall_path,width+.003)
        else:
            path=strip_centerline(points,path)
            item['name']='curved_channel' if abs(turn)>.30 else 'straight_channel'
            footprint=strips(path,width+.003)
        if len(footprint):item['footprint_xy_m']=footprint.tolist()
    item['coarse_width_m']=width;item['center_path_xy_m']=path.tolist()
    reversals=[False,True]
    if item['name'] in ('straight_channel','curved_channel'):
        tree=cKDTree(points[:,:2]);heights=[]
        # Only deck-center points. Rail-only neighborhoods used to invent a
        # second peak on a symmetric bridge and reverse its allowed direction.
        for index,neighbors in enumerate(tree.query_ball_point(path,radius*.6)):
            t=unit(path[min(index+2,len(path)-1)]-path[max(index-2,0)]);n=np.array([-t[1],t[0]])
            q=points[neighbors];q=q[np.abs((q[:,:2]-path[index])@n)<radius*.50]
            heights.append(float(np.quantile(q[:,2],.15)) if len(q)>=3 else np.nan)
        heights=np.asarray(heights);valid=np.isfinite(heights)
        heights=np.interp(np.arange(len(path)),np.flatnonzero(valid),heights[valid]) if valid.any() else np.zeros(len(path))
        heights=ndimage.gaussian_filter1d(heights,1.)
        peaks,_=find_peaks(heights,prominence=.0025,distance=max(3,len(path)//4))
        if len(peaks)>=2 and np.linalg.norm(path[-1]-path[0])/max(float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),1e-9)>.995:
            chosen=sorted(sorted(peaks,key=lambda i:heights[i],reverse=True)[:2]);a,b=chosen
            if heights[a:b+1].min()<min(heights[a],heights[b])*.65 and abs(heights[a]-heights[b])>.003:
                reversals=[bool(heights[b]>heights[a])]
                item['name']='wavy_channel';item['directional_from_observed_heights']=True
        item['coarse_height_profile_m']=list(map(float,heights))
    for reverse in reversals:
        p=path[::-1].copy() if reverse else path.copy()
        tin=tangent(p,True);tout=tangent(p,False)
        item['traversals'].append({'reverse':reverse,'entry_xy_m':p[0].tolist(),'exit_xy_m':p[-1].tolist(),
            'entry_direction_xy':tin.tolist(),'exit_direction_xy':tout.tolist(),'path_xy_m':p.tolist()})
    return item


def refine_entry(item,traversal,points,ball,radius):
    """One local linear/quadratic fit; no model search or full-object pose fit."""
    origin=np.array(traversal['entry_xy_m']);t=unit(np.array(traversal['entry_direction_xy']))
    n=np.array([-t[1],t[0]]);delta=points[:,:2]-origin;s=delta@t;v=delta@n
    take=(s>-.045)&(s<.085)&(np.abs(v)<.09)
    local=points[take];s=s[take];v=v[take]
    if len(s)<35:raise RuntimeError('Too few observed points near the first entrance')
    if item['name']=='lift_gate':
        mouth=float(np.quantile(s,.01));point=origin+mouth*t
        direction=t
    else:
        bins=np.arange(-.045,.085,.003);samples=[]
        arc=item['name']=='arc_wall'
        if arc:
            # Choose the concave-side normal using curvature of the observed path.
            path=np.array(traversal['path_xy_m']);a=np.gradient(path,axis=0);b=np.gradient(a,axis=0)
            if 'observed_circle_center_xy' in item:
                sign=1 if n@(np.asarray(item['observed_circle_center_xy'])-origin)>0 else -1
            else:sign=1 if np.median(np.cross(a,b))>=0 else -1
            for low,high in zip(bins[:-1],bins[1:]):
                q=(s>=low)&(s<high)
                if q.sum()>=3:samples.append([(low+high)/2,np.quantile(v[q],.98 if sign>0 else .02)])
            mouth=float(np.quantile(s,.01))
        else:
            rail=np.zeros(len(s),bool)
            for low,high in zip(bins[:-1],bins[1:]):
                q=(s>=low)&(s<high)
                if q.sum()<4:continue
                base=float(np.quantile(local[q,2],.10))
                high_points=q&(local[:,2]>base+.009)
                left=high_points&(v>0);right=high_points&(v<0)
                if left.sum()<2 or right.sum()<2:
                    left=q&(v>0);right=q&(v<0)
                if left.sum()<2 or right.sum()<2:continue
                l=float(np.quantile(v[left],.03));r=float(np.quantile(v[right],.97))
                if l-r<2*radius-.001:continue
                samples.append([(low+high)/2,(l+r)/2]);rail|=left|right
            left=rail&(v>0);right=rail&(v<0)
            if not left.any() or not right.any():raise RuntimeError('Both sides of first entrance are not observed')
            mouth=(float(np.quantile(s[left],.01))+float(np.quantile(s[right],.01)))/2
        samples=np.array(samples)
        if len(samples)<5:raise RuntimeError('Insufficient boundary samples at first entrance')
        # Use the entrance neighborhood for its tangent; distant curvature
        # and a few cap/rail pixels must not rotate the strike direction.
        local_fit=(samples[:,0]>=mouth+.004)&(samples[:,0]<=mouth+.055)
        if local_fit.sum()>=7:samples=samples[local_fit]
        x=samples[:,0]-mouth;y=samples[:,1]
        design=np.column_stack([np.ones(len(x)),x,x*x]);weights=np.ones(len(x))
        for _ in range(3):
            coef=np.linalg.lstsq(design*weights[:,None],y*weights,rcond=None)[0]
            error=y-design@coef;scale=max(.0004,1.4826*float(np.median(np.abs(error-np.median(error)))))
            weights=np.sqrt(np.minimum(1.,2*scale/np.maximum(np.abs(error),1e-9)))
        value=float(coef[0]);slope=float(coef[1])
        point=origin+mouth*t+value*n;direction=unit(t+slope*n)
        if arc:
            inward=sign*np.array([-direction[1],direction[0]])
            point=point+(radius+.003)*inward
    aim=unit(point-np.asarray(ball)[:2]);angle=math.degrees(math.acos(float(np.clip(aim@direction,-1,1))))
    if angle>5:raise RuntimeError(f'First entrance tangent differs from ball approach by {angle:.1f} degrees')
    return {'entry_xy_m':point.tolist(),'entry_direction_xy':direction.tolist(),
            'method':'local_observed_boundary_quadratic' if item['name']!='lift_gate' else 'local_observed_gate_mouth',
            'roi_point_count':len(local),'approach_angle_deg':angle,
            'boundary_fit_sample_count':len(samples) if item['name']!='lift_gate' else 0,
            'boundary_fit_rms_m':float(np.sqrt(np.mean(error**2))) if item['name']!='lift_gate' else None,
            'coarse_entry_xy_m':traversal['entry_xy_m'],'coarse_direction_xy':traversal['entry_direction_xy']}


def voxel_occupancy(points,resolution=.003):
    """Observed grid runs, retaining concavities that a convex hull fills in."""
    xy=np.floor(points[:,:2]/resolution).astype(int);polygons=[];boxes=[]
    for row in np.unique(xy[:,1]):
        ids=np.flatnonzero(xy[:,1]==row);columns=np.unique(xy[ids,0])
        for run in np.split(columns,np.flatnonzero(np.diff(columns)>1)+1):
            lo=np.array([run[0],row])*resolution;hi=np.array([run[-1]+1,row+1])*resolution
            take=ids[(xy[ids,0]>=run[0])&(xy[ids,0]<=run[-1])];height=float(points[take,2].max())+.001
            polygons.append([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
            boxes.append({'center':[*((lo+hi)/2),height/2],'size':[*(hi-lo),height]})
    return polygons,boxes
