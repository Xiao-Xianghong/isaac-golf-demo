"""Environment-only connected-court sampler. No controller or target perception inputs."""
import math
import numpy as np
from golf_demo_gt_policy.scripts.v9.court_settings import DISTRACTOR_TYPES

OBSTACLES=('cylinder_obstacle','cube_obstacle')
ARC_ENTRY_INSET_M=.003


def rotation(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,-s],[s,c]])


def curve_polygons(radius,width,angle,count=36,center_radius=None):
    center=radius if center_radius is None else center_radius
    t=np.linspace(0,angle,count+1)
    # Circumscribe the outer arc: the coarse placement polygon must contain
    # the finer collision/render mesh, rather than miss its curved edge.
    outer_radius=(radius+width/2)/math.cos(angle/(2*count))
    outer=np.column_stack((outer_radius*np.sin(t),center-outer_radius*np.cos(t)))
    inner=np.column_stack(((radius-width/2)*np.sin(t),center-(radius-width/2)*np.cos(t)))
    return np.array([[outer[i],outer[i+1],inner[i+1],inner[i]] for i in range(count)])


def rectangle(length,width,cy=0):
    return np.array([[[-length/2,cy-width/2],[length/2,cy-width/2],
                      [length/2,cy+width/2],[-length/2,cy+width/2]]])


def model(name,p,ball_radius):
    if name=='lift_gate':
        depth=p['depth_m'];width=p['width_m'];post=p['post_thickness_m']
        path=np.column_stack((np.linspace(-depth/2,depth/2,20),np.zeros(20)))
        return dict(name=name,entry=path[0],exit=path[-1],tin=np.array([1.,0.]),tout=np.array([1.,0.]),
            path=path,footprint=rectangle(depth,width+2*post),
            walls=np.concatenate([rectangle(depth,post,s*(width+post)/2) for s in (-1,1)]))
    if name=='rebound_barrier':
        # Local wall faces +/-Y. Use the -Y face, with ball-center contact
        # offset by its radius. A mirror node has coincident entry and exit.
        contact=np.array([0.,-p['thickness_m']/2-ball_radius])
        s=math.sqrt(.5)
        wall=rectangle(p['length_m'],p['thickness_m'])
        return dict(name=name,entry=contact,exit=contact,tin=np.array([s,s]),tout=np.array([s,-s]),
            path=contact[None,:],footprint=wall,walls=wall,contact_clearance_m=ball_radius-1e-9,
            normal=np.array([0.,-1.]),surface_contact=np.array([0.,-p['thickness_m']/2]))
    if name in OBSTACLES:
        if name=='cube_obstacle':footprint=rectangle(p['side_m'],p['side_m'])
        else:
            # Circumscribed polygon conservatively covers the real cylinder.
            t=np.linspace(0,2*math.pi,64,endpoint=False)
            r=p['radius_m']/math.cos(math.pi/64)
            footprint=np.array([np.column_stack((r*np.cos(t),r*np.sin(t)))])
        return dict(name=name,footprint=footprint,walls=footprint)
    if name in ('arc_barrier','raised_curve'):
        radius=p['radius_m'];angle=math.radians(p['angle_deg'])
        if name=='arc_barrier':
            # radius_m describes the wall midline, not the free inner face.
            # Ports lie on the ball-center arc tangent to that inner face.
            path_radius=radius-p['wall_thickness_m']/2-ball_radius
            if path_radius<=0:raise ValueError('Arc barrier inner radius is too small for the ball')
            footprint=curve_polygons(radius,p['wall_thickness_m'],angle)
            walls=footprint
            # Clearance checks use a polygonal approximation to the circular
            # wall. Its inward chord sagitta must not reject intended contact.
            contact_sagitta=(radius-p['wall_thickness_m']/2)*(1-math.cos(angle/(2*len(walls))))
        else:
            if p['lane_width_m']<2*ball_radius+.004:raise ValueError('Raised curve lane is narrower than the ball clearance')
            path_radius=radius
            footprint=curve_polygons(radius,p['lane_width_m']+2*p['rail_thickness_m'],angle)
            walls=np.concatenate([curve_polygons(radius+sign*(p['lane_width_m']/2+p['rail_thickness_m']/2),p['rail_thickness_m'],angle,center_radius=radius) for sign in (-1,1)])
        ts=np.linspace(0,angle,max(50,int(angle*path_radius/.004)+1))
        path=np.column_stack((path_radius*np.sin(ts),radius-path_radius*np.cos(ts)))
        result=dict(name=name,entry=path[0],exit=path[-1],tin=np.array([1.,0.]),
            tout=np.array([math.cos(angle),math.sin(angle)]),path=path,footprint=footprint,walls=walls)
        if name=='arc_barrier':
            result['contact_clearance_m']=ball_radius-contact_sagitta-1e-9
            result['ball_center_path_radius_m']=path_radius
            result['circle_center']=np.array([0.,radius])
        return result
    if p['width_m']<2*ball_radius+.004:raise ValueError(name+' lane is narrower than the ball clearance')
    length=p['length_m'];width=p['width_m']
    path=np.column_stack((np.linspace(-length/2,length/2,max(50,int(length/.004)+1)),np.zeros(max(50,int(length/.004)+1))))
    return dict(name=name,entry=path[0],exit=path[-1],tin=np.array([1.,0.]),tout=np.array([1.,0.]),
        path=path,footprint=rectangle(length,width+2*p['rail_thickness_m']),
        walls=np.concatenate([rectangle(length,p['rail_thickness_m'],sign*(width/2+p['rail_thickness_m']/2)) for sign in (-1,1)]))


def directed_ports(m,reverse):
    """Active traversal ports: inset only the arc inlet, never its outlet."""
    pin,pout,tin,tout,path=(m['exit'],m['entry'],-m['tout'],-m['tin'],m['path'][::-1]) if reverse else (
        m['entry'],m['exit'],m['tin'],m['tout'],m['path'])
    pin=pin.copy();path=path.copy()
    if m['name']=='arc_barrier':
        if m['ball_center_path_radius_m']<=ARC_ENTRY_INSET_M:
            raise ValueError('Arc ball-center radius must exceed the 3mm inlet inset.')
        radial=path-m['circle_center'];lengths=np.linalg.norm(radial,axis=1)
        u=np.linspace(0.,1.,len(path));weight=1-3*u*u+2*u*u*u
        # This is a clearance/preview reference, not an enforced ball motion.
        # Zero endpoint derivatives preserve both stored tangent directions.
        path-=radial/lengths[:,None]*(ARC_ENTRY_INSET_M*weight[:,None])
        pin=path[0].copy()
    return pin,pout.copy(),tin.copy(),tout.copy(),path


def point_distances(points,polygons):
    """Distance to the union of convex quads; zero for an interior point."""
    a=polygons;b=np.roll(a,-1,axis=1);edge=b-a
    delta=points[:,None,None,:]-a[None,:,:,:]
    cross=edge[None,:,:,0]*delta[:,:,:,1]-edge[None,:,:,1]*delta[:,:,:,0]
    inside=np.all(cross>=-1e-10,axis=2)|np.all(cross<=1e-10,axis=2)
    t=np.clip(np.sum(delta*edge[None,:,:,:],axis=3)/np.sum(edge*edge,axis=2)[None,:,:],0,1)
    dist=np.linalg.norm(delta-t[:,:,:,None]*edge[None,:,:,:],axis=3).min(axis=2)
    dist[inside]=0
    return dist.min(axis=1)


def overlap(a,b):
    # Exact separating-axis checks for all potentially overlapping quad pairs.
    lo_a=a.min(axis=1);hi_a=a.max(axis=1);lo_b=b.min(axis=1);hi_b=b.max(axis=1)
    pairs=np.argwhere(np.all(hi_a[:,None,:]>lo_b[None,:,:]+1e-9,axis=2)&
        np.all(hi_b[None,:,:]>lo_a[:,None,:]+1e-9,axis=2))
    for i,j in pairs:
        u,v=a[i],b[j];edges=np.concatenate([np.roll(u,-1,axis=0)-u,np.roll(v,-1,axis=0)-v])
        axes=np.column_stack((-edges[:,1],edges[:,0]));pu=u@axes.T;pv=v@axes.T
        if np.all(np.minimum(pu.max(axis=0),pv.max(axis=0))-np.maximum(pu.min(axis=0),pv.min(axis=0))>1e-9):return True
    return False


def line_samples(a,b):
    return np.linspace(a,b,max(2,int(np.ceil(np.linalg.norm(b-a)/.004))+1))


def place_obstacles(names,models,rng,ball,hole,base,low,high,route,placed,ball_radius,hole_radius):
    """Sample centers on the direct segment, without occupying the bypass."""
    obstacles=[]
    for name in rng.permutation(names):
        m=models[name];found=None
        for _ in range(64):
            t=float(rng.uniform(.08,.92));center=ball+t*(hole-ball)
            yaw=float(rng.uniform(-math.pi/4,math.pi/4)) if name=='cube_obstacle' else 0.
            footprint=m['footprint']@rotation(yaw).T+center
            if np.any(footprint<low+.005) or np.any(footprint>high-.005):continue
            if point_distances(base[None,:],footprint)[0]<.24:continue
            if point_distances(hole[None,:],footprint)[0]<hole_radius+.005:continue
            if any(overlap(footprint,o['footprint']) for o in placed+obstacles):continue
            if point_distances(route,footprint).min()<ball_radius+.0025:continue
            found=dict(name=str(name),translation=center,yaw=yaw,footprint=footprint,segment_t=t)
            break
        if found is None:return None
        obstacles.append(found)
    return obstacles


def _sample_route_layout(config,rng,ball,base,bounds,hole_bounds,ball_radius,hole_radius,max_attempts=30000,
                         minimum_initial_gap=.25):
    all_selected=[name for name,entry in config['components'].items() if entry['enabled']]
    selected=[name for name in all_selected if name not in OBSTACLES]
    obstacle_names=[name for name in all_selected if name in OBSTACLES]
    models={name:model(name,config['components'][name]['parameters'],ball_radius) for name in all_selected}
    ball=np.array(ball,dtype=float);base=np.array(base,dtype=float)
    low,high=np.asarray(bounds,dtype=float);hlo,hhi=np.asarray(hole_bounds,dtype=float)
    if not selected:
        if obstacle_names:raise ValueError('Direct-line obstacles need a turning route component to bypass them.')
        hole=rng.uniform(hlo,hhi)
        return {'version':2,'hole_xy':hole.tolist(),'components':[],'obstacles':[],'connections':[],
            'route_xy':[ball.tolist(),hole.tolist()],'sampling_attempts':1,'selected':[],
            'ball_radius_m':ball_radius,'geometric_route_only':True}
    if obstacle_names and not any(n in selected for n in ('arc_barrier','raised_curve','rebound_barrier')):
        raise ValueError('A straight route cannot bypass an obstacle centered on the ball-hole segment.')
    rejection_counts={}
    maximum_initial_gap=max(1.1 if len(selected)==1 else .45,minimum_initial_gap+.18)
    def reject(reason):rejection_counts[reason]=rejection_counts.get(reason,0)+1
    for attempt in range(1,max_attempts+1):
        order=list(rng.permutation(selected));heading=0.
        cursor=np.zeros(2);placed=[];connections=[];failed=False
        for index,name in enumerate(order):
            m=models[name];reverse=name!='wave_ramp' and bool(rng.integers(2))
            pin,pout,tin,tout,path=directed_ports(m,reverse)
            gap=rng.uniform(minimum_initial_gap,maximum_initial_gap) if index==0 else rng.uniform(.015,.10)
            direction=np.array([math.cos(heading),math.sin(heading)])
            entry=cursor+gap*direction
            yaw=heading-math.atan2(tin[1],tin[0]);rot=rotation(yaw);shift=entry-rot@pin
            footprint=m['footprint']@rot.T+shift
            if any(overlap(footprint,other['footprint']) for other in placed):
                reject('component_overlap');failed=True;break
            exit=rot@pout+shift;out_direction=rot@tout
            connections.append(dict(start=cursor.copy(),end=entry.copy(),direction=direction,
                previous=index-1,next=index))
            placed.append(dict(name=name,translation=shift,yaw=yaw,reverse=reverse,
                entry=entry,exit=exit,tin=direction,tout=out_direction,
                footprint=footprint,walls=m['walls']@rot.T+shift,path=path@rot.T+shift))
            cursor=exit;heading=math.atan2(out_direction[1],out_direction[0])
        if failed:continue
        final_direction=np.array([math.cos(heading),math.sin(heading)])
        hole=cursor+rng.uniform(.07,1.2 if len(selected)==1 else .70)*final_direction
        global_yaw=rng.uniform(-.40,.40)-math.atan2(hole[1],hole[0])
        global_rot=rotation(global_yaw)
        for item in placed:
            for key in ('translation','entry','exit','path','footprint','walls'):
                item[key]=item[key]@global_rot.T+ball
            for key in ('tin','tout'):item[key]=global_rot@item[key]
            item['yaw']+=global_yaw
        for c in connections:
            for key in ('start','end'):c[key]=global_rot@c[key]+ball
            c['direction']=global_rot@c['direction']
        cursor=global_rot@cursor+ball;hole=global_rot@hole+ball
        final_direction=global_rot@final_direction
        if any(np.any(p['footprint']<low+.005) or np.any(p['footprint']>high-.005) for p in placed):
            reject('component_bounds');continue
        if any(point_distances(base[None,:],p['footprint'])[0]<.24 for p in placed):
            reject('robot_clearance');continue
        if np.any(hole<hlo) or np.any(hole>hhi):reject('hole_bounds');continue
        connections.append(dict(start=cursor.copy(),end=hole,direction=final_direction,previous=len(placed)-1,next=-1))
        route=np.concatenate([np.concatenate([line_samples(c['start'],c['end']),placed[i]['path']])
            for i,c in enumerate(connections[:-1])]+[line_samples(cursor,hole)])
        if np.any(route<low+ball_radius) or np.any(route>high-ball_radius):reject('route_bounds');continue
        if np.linalg.norm(route-base,axis=1).min()<.24+ball_radius:reject('route_robot_clearance');continue
        # Sampled clearance margin .0025m covers half the .004m sample
        # spacing plus arc chord error; fits the 1.2-ball-diameter lane.
        for i,item in enumerate(placed):
            for j,other in enumerate(placed):
                obstacles=other['walls'] if i==j else other['footprint']
                clearance=(models[item['name']].get('contact_clearance_m',ball_radius+.0025)
                    if i==j else ball_radius+.0025)
                if point_distances(item['path'],obstacles).min()<clearance:
                    reject('component_route_blocked:'+item['name']+':'+other['name']);failed=True;break
            if failed:break
        if failed:continue
        for c in connections:
            samples=line_samples(c['start'],c['end'])
            for j,other in enumerate(placed):
                obstacles=other['walls'] if j in (c['previous'],c['next']) else other['footprint']
                clearance=(models[other['name']].get('contact_clearance_m',ball_radius+.0025)
                    if j in (c['previous'],c['next']) else ball_radius+.0025)
                if point_distances(samples,obstacles).min()<clearance:
                    reject('connector_blocked');failed=True;break
            if failed:break
        if failed:continue
        if any(point_distances(hole[None,:],p['footprint'])[0]<hole_radius+.005 for p in placed):
            reject('hole_overlap');continue
        obstacles=place_obstacles(obstacle_names,models,rng,ball,hole,base,low,high,route,placed,ball_radius,hole_radius)
        if obstacles is None:reject('no_direct_segment_obstacle_space');continue
        entries=[]
        for p in placed:
            entries.append({'name':p['name'],'translation_xy_m':p['translation'].tolist(),'yaw_rad':float(p['yaw']),
                'reverse':p['reverse'],'entry_xy_m':p['entry'].tolist(),'exit_xy_m':p['exit'].tolist(),
                'entry_direction_xy':p['tin'].tolist(),'exit_direction_xy':p['tout'].tolist(),
                'path_xy_m':p['path'].tolist()})
        obstacle_entries=[{'name':o['name'],'role':'obstacle','translation_xy_m':o['translation'].tolist(),
            'yaw_rad':o['yaw'],'direct_segment_t':o['segment_t']} for o in obstacles]
        return {'version':2,'hole_xy':hole.tolist(),'components':entries,'obstacles':obstacle_entries,'selected':all_selected,
            'connections':[{'from':c['start'].tolist(),'to':c['end'].tolist(),'direction_xy':c['direction'].tolist()} for c in connections],
            'route_xy':route.tolist(),'sampling_attempts':attempt,'rejected':rejection_counts,
            'ball_radius_m':ball_radius,'geometric_route_only':True}
    raise RuntimeError(f'No connected court fits the selected dimensions in this field after {max_attempts} attempts: {rejection_counts}. Reduce lengths/angles or select fewer components; no component was silently dropped.')


def place_distractors(config,requested,rng,layout,ball,base,bounds,ball_radius,hole_radius):
    """Same physical objects, kept clear of both direct segment and true route."""
    low,high=np.asarray(bounds,dtype=float);ball=np.asarray(ball,dtype=float);base=np.asarray(base,dtype=float)
    hole=np.array(layout['hole_xy']);route=np.array(layout['route_xy']);direct=line_samples(ball,hole)
    occupied=[]
    for p in layout['components']+layout['obstacles']:
        local=model(p['name'],config['components'][p['name']]['parameters'],ball_radius)
        occupied.append(local['footprint']@rotation(p['yaw_rad']).T+np.array(p['translation_xy_m']))
    result=[]
    # Largest first reduces packing failures without selecting fewer copies.
    local_models={n:model(n,config['components'][n]['parameters'],ball_radius) for n in requested}
    order=sorted(requested,key=lambda n:np.prod(np.ptp(local_models[n]['footprint'].reshape(-1,2),axis=0)),reverse=True)
    for name in order:
        local=local_models[name]
        for index in range(1,requested[name]+1):
            found=None
            for _ in range(250):
                yaw=float(rng.uniform(-math.pi,math.pi));shift=rng.uniform(low,high)
                footprint=local['footprint']@rotation(yaw).T+shift
                if np.any(footprint<low+.005) or np.any(footprint>high-.005):continue
                if point_distances(base[None,:],footprint)[0]<.24:continue
                if point_distances(hole[None,:],footprint)[0]<hole_radius+.005:continue
                if point_distances(ball[None,:],footprint)[0]<ball_radius+.005:continue
                if any(overlap(footprint,other) for other in occupied):continue
                if point_distances(direct,footprint).min()<ball_radius+.0025:continue
                if point_distances(route,footprint).min()<ball_radius+.0025:continue
                found={'id':f'distractor_{name}_{index:03d}','name':name,'role':'distractor',
                    'translation_xy_m':shift.tolist(),'yaw_rad':yaw}
                occupied.append(footprint);result.append(found);break
            if found is None:return None
    return result


def sample_layout(config,rng,ball,base,bounds,hole_bounds,ball_radius,hole_radius,max_attempts=30000,
                  minimum_initial_gap=.25):
    requested={name:config['components'][name]['distractors']['count'] for name in DISTRACTOR_TYPES
        if config['components'][name]['distractors']['enabled']}
    remaining=max_attempts;total_attempts=0
    for _ in range(32 if requested else 1):
        if remaining<=0:break
        layout=_sample_route_layout(config,rng,ball,base,bounds,hole_bounds,ball_radius,hole_radius,remaining,
                                    minimum_initial_gap)
        total_attempts+=layout['sampling_attempts'];remaining-=layout['sampling_attempts']
        distractors=place_distractors(config,requested,rng,layout,ball,base,bounds,ball_radius,hole_radius) if requested else []
        if distractors is None:continue
        layout.update(version=3,distractors=distractors,distractor_counts=requested,
            sampling_attempts=total_attempts)
        return layout
    raise RuntimeError(f'Could not place every requested distractor without blocking the direct line or true route: {requested}. '
        'Reduce distractor counts/sizes or change the selected route components; no copies were silently dropped.')
