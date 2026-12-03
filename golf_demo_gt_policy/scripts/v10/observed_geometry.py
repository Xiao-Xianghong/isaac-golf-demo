"""Recover ports from scene measurements without a component library."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from golf_demo_gt_policy.scripts.v9.cloud_ports import (
    coarse_object, fit_circle, metric_instances, strip_centerline, strips, tangent, unit,
)


def arc_measurement(identifier, points, radius):
    """Infer a thin curved wall from its footprint and offset the ball center."""
    xy = points[:, :2]
    center, middle = fit_circle(xy)
    q = xy - center
    distance = np.linalg.norm(q, axis=1)
    inside, outside = np.quantile(distance, [.01, .99])
    width = outside - inside
    phi = np.arctan2(q[:, 1], q[:, 0])
    order = np.sort(phi)
    gap = np.argmax(np.diff(np.r_[order, order[0] + 2*np.pi]))
    cut = order[(gap + 1) % len(order)]
    theta = (phi - cut) % (2*np.pi)
    low, high = np.quantile(theta, [.002, .998])
    if not (.010 < inside-radius and .002 < width < radius
            and np.linalg.norm(np.ptp(xy,axis=0))>5*radius and .75 < high-low < 3.6
            and width < .22*middle):
        return None
    theta = np.linspace(low+cut, high+cut, 60)
    unit_vectors = np.column_stack((np.cos(theta), np.sin(theta)))
    wall = center + (inside + outside)/2*unit_vectors
    path = center + (inside-radius)*unit_vectors
    item = observed_box(identifier, points)
    item.update(name='arc_wall', footprint_xy_m=strips(wall,width+.0015).tolist(),
                observed_circle_center_xy=center.tolist(), center_path_xy_m=path.tolist(),
                coarse_width_m=float(width), pose_kind='observed_arc_center_and_mouth_heading')
    set_ports(item, path, radius)
    return item, (center, inside, outside, cut+low, high-low)


def observed_box(identifier, points):
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    height = float(points[:, 2].max() + .003)
    return {'id': identifier, 'name': 'obstacle', 'source': 'observed_point_cloud',
            'translation_xy_m': ((low+high)/2).tolist(), 'yaw_rad': 0.,
            'observed_box_m': {'size': [*(high-low+.004),height], 'center_z': height/2},
            'footprint_xy_m': [], 'traversals': []}


def set_ports(item, path, radius):
    direction = tangent(path, True)
    item['yaw_rad'] = float(np.arctan2(direction[1], direction[0]))
    item['traversals'] = []
    for reverse in (False, True):
        p = (path[::-1] if reverse else path).copy()
        tin, tout = tangent(p, True), tangent(p, False)
        if item['name'] == 'arc_wall':
            center = np.asarray(item['observed_circle_center_xy'])
            # Entry clearance comes from the ball radius and observed wall.
            p[0] += .003*unit(center-p[0])
        item['traversals'].append({'reverse': reverse, 'entry_xy_m': p[0].tolist(),
            'exit_xy_m': p[-1].tolist(),'entry_direction_xy': tin.tolist(),
            'exit_direction_xy': tout.tolist(),'path_xy_m': p.tolist()})


def planar_clusters(cloud, mask, bounds, closing):
    """Label neighboring world XY pixels even when the deck meets the floor."""
    lo,hi=np.asarray(bounds)
    resolution=.0015
    v,u=np.nonzero(mask)
    cells=np.rint((cloud[v,u,:2]-lo)/resolution).astype(int)
    size=np.ceil((hi-lo)/resolution).astype(int)+2
    grid=np.zeros((size[1],size[0]),np.uint8)
    grid[cells[:,1],cells[:,0]]=1
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((closing,closing),np.uint8))
    _,labels,_,_=cv2.connectedComponentsWithStats(grid,connectivity=8)
    numbers=labels[cells[:,1],cells[:,0]]
    for label in np.unique(numbers):
        take=numbers==label
        if label==0 or take.sum()<140:
            continue
        out=np.zeros_like(mask)
        out[v[take],u[take]]=True
        yield out,cloud[out]


def contiguous_extent(distances, gap):
    distances=np.sort(distances[distances>=0.])
    jumps=np.flatnonzero(np.diff(np.r_[0.,distances])>gap)
    if len(jumps):
        return float(distances[jumps[0]-1]) if jumps[0] else 0.
    return float(distances[-1]) if len(distances) else 0.


def measured_channel_path(path, xyz, curved, ball_radius):
    """Follow the two observed rails when the color mask sees only one side of the deck."""
    if not curved:
        direction=unit(path[-1]-path[0])
        normal=np.array([-direction[1],direction[0]])
        center=(path[0]+path[-1])/2
        delta=xyz[:,:2]-center
        along,across=delta@direction,delta@normal
        half=np.linalg.norm(path[-1]-path[0])/2
        rails=(np.abs(across)<2.6*ball_radius)&(np.abs(along)<half+.006)
        if rails.sum()<100:
            return path,None
        samples=[]
        for a,b in zip(np.linspace(-half,half,22)[:-1],np.linspace(-half,half,22)[1:]):
            section=across[rails&(along>=a)&(along<b)]
            if len(section)<15:
                continue
            left,right=np.quantile(section,[.015,.985])
            if right-left>1.7*ball_radius:
                samples.append(((a+b)/2,(left+right)/2,right-left))
        if len(samples)<7:
            return path,None
        samples=np.asarray(samples)
        width=float(np.median(samples[:,2]))
        consistent=np.abs(samples[:,2]-width)<.006
        if np.count_nonzero(consistent)>=7:
            samples=samples[consistent]
            width=float(np.median(samples[:,2]))
        design=np.column_stack((np.ones(len(samples)),samples[:,0]))
        weights=np.ones(len(samples))
        for _ in range(3):
            bias,slope=np.linalg.lstsq(design*weights[:,None],samples[:,1]*weights,rcond=None)[0]
            error=samples[:,1]-(bias+slope*samples[:,0])
            weights=np.sqrt(np.minimum(1.,.002/np.maximum(abs(error),1e-9)))
        result=path+(bias+((path-center)@direction)[:,None]*slope)*normal
        forward=unit(result[-1]-result[0])
        normal=np.array([-forward[1],forward[0]])
        # The yellow surface can fade into the ground. Follow observed rail
        # continuity to measure the end instead of extrapolating a stock length.
        for index,sign in ((0,-1),(-1,1)):
            offset=xyz[:,:2]-result[index]
            along=sign*(offset@forward)
            across=offset@normal
            near=(along>-.012)&(along<.25)&(np.abs(np.abs(across)-width/2)<.012)
            extensions=[]
            for side in (-1,1):
                extensions.append(contiguous_extent(along[near&(side*across>0)],.006))
            # An adjacent rail on just one side is not a channel continuation.
            result[index]+=sign*min(extensions)*forward
        return np.linspace(result[0],result[-1],len(result)),width

    center,dist=fit_circle(path)
    anchor=np.arctan2(*(path[len(path)//2]-center)[::-1])
    expected=(np.arctan2((path-center)[:,1],(path-center)[:,0])-anchor+np.pi)%(2*np.pi)-np.pi
    low,high=min(expected[0],expected[-1]),max(expected[0],expected[-1])
    delta=xyz[:,:2]-center
    angle=(np.arctan2(delta[:,1],delta[:,0])-anchor+np.pi)%(2*np.pi)-np.pi
    radial=np.linalg.norm(delta,axis=1)
    rails=(np.abs(radial-dist)<2.6*ball_radius)&(angle>low-.025)&(angle<high+.025)
    samples=[]
    for a,b in zip(np.linspace(low,high,28)[:-1],np.linspace(low,high,28)[1:]):
        section=radial[rails&(angle>=a)&(angle<b)]
        if len(section)<15:
            continue
        inner,outer=np.quantile(section,[.015,.985])
        if outer-inner>1.7*ball_radius:
            d=(inner+outer)/2
            t=anchor+(a+b)/2
            samples.append((center[0]+d*np.cos(t),center[1]+d*np.sin(t),outer-inner))
    if len(samples)<7:
        return path,None
    samples=np.asarray(samples)
    center,dist=fit_circle(samples[:,:2])
    theta=np.unwrap(np.arctan2((path-center)[:,1],(path-center)[:,0]))
    width=float(np.median(samples[:,2]))
    delta=xyz[:,:2]-center
    radial_error=np.linalg.norm(delta,axis=1)-dist
    measured_angle=np.arctan2(delta[:,1],delta[:,0])
    sign=np.sign(theta[-1]-theta[0])
    for index,sense in ((0,-sign),(-1,sign)):
        along=sense*((measured_angle-theta[index]+np.pi)%(2*np.pi)-np.pi)*dist
        near=(along>-.012)&(along<.18)&(np.abs(np.abs(radial_error)-width/2)<.012)
        extension=min(contiguous_extent(along[near&(side*radial_error>0)],.006) for side in (-1,1))
        theta[index]+=sense*extension/dist
    theta=np.linspace(theta[0],theta[-1],len(path))
    return center+dist*np.column_stack((np.cos(theta),np.sin(theta))),width


def deck_measurements(cloud, rgb, depth, prior, occupied, radius):
    # In the current demo, a channel's walking surface is yellow. This is an
    # appearance cue. All extents, widths, headings and radial fits use depth.
    hue,saturation,value=np.moveaxis(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),-1,0)
    lo,hi=np.asarray(prior['field_bounds_xy'])
    yellow=(hue>=23)&(hue<=36)&(saturation>35)&(value>105)
    yellow&=np.isfinite(depth)&(depth>0)&~occupied
    yellow&=(cloud[:,:,2]>-.0015)&(cloud[:,:,2]<.09)
    yellow&=np.all((cloud[:,:,:2]>=lo)&(cloud[:,:,:2]<=hi),axis=2)
    bounds=prior['field_bounds_xy']
    raised=np.isfinite(depth)&(depth>0)&~occupied
    raised&=(cloud[:,:,2]>.007)&(cloud[:,:,2]<.075)
    raised&=np.all((cloud[:,:,:2]>=lo)&(cloud[:,:,:2]<=hi),axis=2)
    rails=cloud[raised]
    regions=sorted(planar_clusters(cloud,yellow,bounds,5),key=lambda item:-len(item[1]))
    for seed,points in regions:
        if np.count_nonzero(seed&occupied)>.5*len(points):
            continue
        xy=points[:,:2]
        center=xy.mean(axis=0)
        _,axes=np.linalg.eigh(np.cov(xy.T))
        axis=axes[:,-1]
        s=(xy-center)@axis
        a,b=np.quantile(s,[.002,.998])
        if b-a<4*radius or np.ptp(points[:,2])<.002:
            continue
        rectangle=cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32))).astype(float)
        edges=np.roll(rectangle,-1,axis=0)-rectangle
        lengths=np.linalg.norm(edges,axis=1)
        elongated=max(lengths)>4.3*min(lengths)
        if elongated:
            t=unit(edges[np.argmax(lengths)])
            origin=rectangle.mean(axis=0)
            s=(xy-origin)@t
            low,high=np.quantile(s,[.001,.999])
            path=origin+np.linspace(low,high,60)[:,None]*t
        else:
            prototype=np.stack([center+a*axis,center+b*axis])
            path=strip_centerline(points,prototype)
        if len(path)<10:
            continue
        d,idx=cKDTree(path).query(xy)
        width=2*float(np.quantile(d,.93))
        if not (.55*radius<width<4.7*radius and b-a>2.0*width):
            continue
        profile=[]
        for k in range(len(path)):
            sel=(np.abs(idx-k)<=1)&(d<.33*width)
            profile.append(float(np.median(points[sel,2])) if sel.any() else np.nan)
        profile=np.asarray(profile)
        visible=np.flatnonzero(np.isfinite(profile))
        if len(visible)<10:
            continue
        profile=gaussian_filter1d(np.interp(np.arange(len(path)),visible,profile[visible]),1.)
        length=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        curved=not elongated and np.linalg.norm(path[-1]-path[0])<.985*length
        path,rail_width=measured_channel_path(path,rails,curved,radius)
        width=rail_width if rail_width is not None else width
        item=observed_box('',points)
        item.update(name='curved_channel' if curved else 'straight_channel',
                    footprint_xy_m=strips(path,width+.004).tolist(),
                    coarse_width_m=width,center_path_xy_m=path.tolist(),
                    coarse_height_profile_m=profile.tolist(),
                    pose_kind='measured_deck_center_and_heading')
        set_ports(item,path,radius)
        peaks,_=find_peaks(profile,prominence=.0025,distance=len(profile)//4)
        if not curved and len(peaks)==2:
            a,b=peaks
            if abs(profile[a]-profile[b])>.002 and min(profile[a:b+1])<min(profile[a],profile[b])*.70:
                item['name']='wavy_channel'
                item['traversals']=[item['traversals'][int(profile[b]>profile[a])]]
        yield item,seed,path,width


def measure_objects(cloud, depth, prior, ball, rgb, checkpoint=lambda:None):
    """Measure channel decks, thin walls, gates and residual obstacle occupancy."""
    radius=prior['ball_radius_m']
    valid,regions=metric_instances(cloud,depth,prior,ball)
    items=[]
    assigned=np.zeros_like(valid)
    def put(item,mask):
        item['id']=f'object_{len(items)+1:02d}'
        points=cloud[mask]
        hull=cv2.convexHull(points[:,:2].astype(np.float32))
        outline=cv2.approxPolyDP(hull,.0006,True).reshape(-1,2)
        if len(outline)>=3:
            item['observed_collision_xy_m']=outline.tolist()
        items.append((item,mask,points))
        assigned[:] |= mask

    for mask,points in regions:
        if len(points) and prior.get('scene_can_have_gate',True) and points[:,2].max()>.09:
            item=coarse_object('',points,radius,detect_gate=True)
            if item['name']=='lift_gate':
                put(item,mask)

    heights=cloud[:,:,2]
    z=heights[valid&~assigned&(heights>.006)&(heights<.09)]
    step=.0005
    counts=np.bincount(np.rint(z/step).astype(int))
    levels=sorted(np.flatnonzero(counts>=140),key=lambda idx:-counts[idx])
    for level in levels[:8]:
        checkpoint()
        top_height=float(level*step)
        mask=valid&~assigned&(np.abs(heights-top_height)<=.00025)
        if mask.sum()<140:
            continue
        for seed,points in planar_clusters(cloud,mask,prior['field_bounds_xy'],3):
            measured=arc_measurement('',points,radius)
            if measured is None:
                continue
            item,(center,inside,outside,theta,span)=measured
            rr,cc=np.nonzero(valid&~assigned)
            xyz=cloud[rr,cc]
            rel=xyz[:,:2]-center
            radial=np.linalg.norm(rel,axis=1)
            phi=(np.arctan2(rel[:,1],rel[:,0])-theta+.025)%(2*np.pi)-.025
            take=(radial>inside-.0015)&(radial<outside+.0015)&(phi>-.025)&(phi<span+.025)
            if seed.sum()<.18*np.count_nonzero(take) or np.count_nonzero(take&(xyz[:,2]>top_height+.0015))>.05*np.count_nonzero(take):
                continue
            grown=seed.copy()
            grown[rr[take&(xyz[:,2]<top_height+.001)],cc[take&(xyz[:,2]<top_height+.001)]]=True
            put(item,grown)

    # In overhead view, continuous depth support usually gives both rails
    # and the complete channel. Color only proposes alternatives for split
    # or contaminated geometric regions.
    for mask,points in planar_clusters(cloud,valid&~assigned,prior['field_bounds_xy'],7):
        checkpoint()
        item=coarse_object('',points,radius,detect_gate=False)
        if item['name'] not in ('straight_channel','curved_channel','wavy_channel'):
            continue
        path=np.array(item['center_path_xy_m'])
        chord=np.linalg.norm(path[-1]-path[0])
        width=item['coarse_width_m']
        if chord<5*radius or not (1.7*radius<width<5*radius):
            continue
        inside,_=cKDTree(path).query(points[:,:2])
        if np.quantile(inside,.93)>width/2+.016:
            continue
        # Keep the measured direction of asymmetric double ramps.
        t=np.asarray(item['traversals'][0]['entry_direction_xy'])
        item['yaw_rad']=float(np.arctan2(t[1],t[0]))
        if item['name']!='wavy_channel':
            length=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
            item['name']='curved_channel' if chord<.985*length else 'straight_channel'
        item['pose_kind']='measured_depth_channel_center_and_heading'
        put(item,mask)

    for item,seed,path,width in deck_measurements(cloud,rgb,depth,prior,assigned,radius):
        checkpoint()
        rr,cc=np.nonzero(valid&~assigned)
        xyz=cloud[rr,cc]
        distances,indices=cKDTree(path).query(xyz[:,:2])
        take=(distances<width/2+.010)&(xyz[:,2]<.09)
        delta=xyz[:,:2]-path[indices]
        tin=tangent(path);tout=tangent(path,False)
        take&=((indices!=0)|(delta@tin>-.002))&((indices!=len(path)-1)|(delta@tout<.002))
        grown=seed.copy()
        grown[rr[take],cc[take]]=True
        put(item,grown)

    for mask,points in planar_clusters(cloud,valid&~assigned,prior['field_bounds_xy'],5):
        if len(points)<140:
            continue
        item=observed_box('',points)
        hull=cv2.convexHull(points[:,:2].astype(np.float32)).reshape(-1,2)
        if len(hull)>=3:
            item['footprint_xy_m']=[hull.tolist()]
            put(item,mask)
    return items


def refine_measured_entry(item,traversal,points,ball,radius):
    # The ports are already fitted to the complete observed rails/ring.
    # A route-coherence check catches a doorway/lane facing away from the ball.
    point=np.asarray(traversal['entry_xy_m'])
    direction=np.asarray(traversal['entry_direction_xy'])
    approach=unit(point-np.asarray(ball)[:2])
    angle=float(np.degrees(np.arccos(np.clip(approach@direction,-1.,1.))))
    if angle>5.:
        raise RuntimeError(f'First observed mouth differs from the approach by {angle:.1f} degrees')
    return dict(entry_xy_m=point.tolist(),entry_direction_xy=direction.tolist(),
                coarse_entry_xy_m=point.tolist(),coarse_direction_xy=direction.tolist(),
                approach_angle_deg=angle,method='measured_wall_or_channel_fit',roi_point_count=len(points))
