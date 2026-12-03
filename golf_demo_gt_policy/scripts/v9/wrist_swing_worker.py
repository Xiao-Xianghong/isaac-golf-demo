"""CPU preparation/trajectory planner using the existing SciPy environment."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,math,itertools,time
import numpy as np
from scipy.optimize import brentq,least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from golf_demo_gt_policy.scripts.v9.wrist_kinematics import WristKinematics, sample_segment, sample_trajectory
from golf_demo_gt_policy.scripts.v9.court_layout import model,rotation,overlap,rectangle
from golf_demo_gt_policy.scripts.v9.wrist_swing_collision import CourtSolids,HEAD_CENTER,HEAD_HALF

def plan(request):
    k=WristKinematics(request['base_position'],request['base_rotation'],request['length'])
    prehit=np.array(request['ball'])-(request['ball_radius']+request['clearance'])*np.array(request['direction'])
    optimize = request.get('optimize_preparation',False)
    fast = 'approach_ik_step_m' in request
    ik_s = 0.
    started = time.perf_counter()
    rejected=[]
    for joint in request.get('swing_joints',[request['swing_joint']]):
        start_ik=time.perf_counter()
        try:
            candidates=k.solve(prehit,np.array(request['direction']),np.array(request['q']),joint=joint,
                all_candidates=True,seed_count=request.get('ik_seed_count',24 if optimize else 16))
        except RuntimeError as exc:
            rejected.append(f'J{joint}: {exc}');print('WRIST_REJECT '+rejected[-1],flush=True);continue
        finally:
            ik_s+=time.perf_counter()-start_ik
        plans=[]
        for index,sol in enumerate(candidates):
            label=f'J{joint} candidate {index+1}/{len(candidates)}'
            heights=request.get('approach_heights_m',(.05,.16) if optimize else (.16,))
            if fast:
                try:
                    aligned=align_impact(request,k,sol)
                    paths=iter(approach_paths(request,k,aligned[0],heights))
                    while True:
                        start_ik=time.perf_counter()
                        try:
                            lift,initial,descent=next(paths)
                        except StopIteration:
                            break
                        finally:
                            ik_s+=time.perf_counter()-start_ik
                        result=plan_pose(request,k,aligned,initial,descent)
                        plans.append((f'{label} lift={lift:.3f}m', result))
                except RuntimeError as exc:
                    rejected.append(f'{label}: {exc}')
                    print('WRIST_REJECT '+rejected[-1],flush=True)
            else:
                for lift in heights:
                    start_ik=time.perf_counter()
                    try:
                        aligned=align_impact(request,k,sol)
                        _,initial,descent=next(approach_paths(request,k,aligned[0],(lift,)))
                    except RuntimeError as exc:
                        rejected.append(f'{label} lift>={lift:.2f}m: {exc}')
                        print('WRIST_REJECT '+rejected[-1],flush=True)
                        continue
                    finally:
                        ik_s+=time.perf_counter()-start_ik
                    result=plan_pose(request,k,aligned,initial,descent)
                    try:
                        result.update(validate_trajectory(request,k,result['segments']))
                    except RuntimeError as exc:
                        rejected.append(f'{label} lift>={lift:.2f}m: {exc}')
                        print('WRIST_REJECT '+rejected[-1],flush=True)
                        continue
                    if not optimize:
                        result['rejected_candidates']=rejected
                        return result
                    plans.append((f'{label} lift>={lift:.2f}m',result))
        for _,result in plans:
            prep=[seg for seg in result['segments'] if seg['label'] in ('prepare','descent')]
            travel=sum(np.abs(np.diff(seg['q_path'],axis=0)).sum(axis=0) for seg in prep)
            result.update(preparation_s=prep[-1]['end'],
                          max_preparation_joint_travel_deg=float(np.degrees(travel.max())))
        if plans:
            while plans:
                fastest=min(result['preparation_s'] for _,result in plans)
                shortlist=[pair for pair in plans if pair[1]['preparation_s']<=fastest*1.10]
                label,chosen=min(shortlist,key=lambda pair:(pair[1]['max_preparation_joint_travel_deg'],
                                      pair[1]['preparation_s'],pair[1]['strike_end']))
                plans.remove((label,chosen))
                try:
                    if fast:
                        chosen.update(validate_trajectory(request,k,chosen['segments']))
                    if not (request.get('incoming_ball',False) or request.get('stationary_ball',False)):
                        from golf_demo_gt_policy.scripts.v10.timing import safe_preparation
                        probe=SimpleNamespace(kin=k,ball_start=np.asarray(request['ball']),radius=request['ball_radius'],
                            strike_start=chosen['strike_start'],desired=lambda t:sample_trajectory(chosen['segments'],t))
                        safe=safe_preparation(probe)
                        if not np.any(np.logical_and.reduce([np.roll(safe,shift) for shift in range(-2,5)])):
                            raise RuntimeError('Preparation has no safe start phase for the moving ball')
                except RuntimeError as exc:
                    rejected.append(f'{label}: {exc}')
                    print('WRIST_REJECT '+rejected[-1],flush=True)
                    continue
                total=time.perf_counter()-started
                chosen['planning_timing_wall_s']={'ik':ik_s,'selection':total-ik_s,'total':total}
                chosen['selected_candidate']=label
                chosen['rejected_candidates']=rejected
                return chosen
    if request.get('stationary_ball') and 'ik_seed_count' not in request:
        print('WRIST_RETRY V10 initial poses rejected; trying 48 IK seeds per axis sign.',flush=True)
        return plan(dict(request,ik_seed_count=48))
    raise RuntimeError('No executable J5/J6 single-joint trajectory. '+'; '.join(rejected))


def align_impact(request,k,sol):
    """Adjust terminal roll before swinging, using the actual predicted contact."""
    ball = np.asarray(request['ball'])
    direction = np.asarray(request['direction'])
    side = np.cross([0.,0.,1.],direction)
    radius = request['ball_radius']
    driver = sol['driver']
    arc = sol['follow'][driver]-sol['back'][driver]
    axis,pivot = sol['axis'],sol['pivot']
    ball_offset = ball-pivot
    axial = axis*np.dot(axis,ball_offset)
    radial = ball_offset-axial
    transverse = np.cross(axis,radial)
    fractions = np.linspace(0.,1.,361)

    def sample_at_roll(roll):
        back = sol['back'].copy()
        back[6] = roll
        _,initial = k.fk(back)
        rotation0 = initial[:3,:3]
        origin = pivot-initial[:3,3]+axial

        def local(fraction):
            angle = np.asarray(fraction)[...,None]*arc
            relative = origin+np.cos(angle)*radial-np.sin(angle)*transverse
            return relative@rotation0-HEAD_CENTER

        def gap(fraction):
            point = local(fraction)
            return np.linalg.norm(np.maximum(np.abs(point)-HEAD_HALF,0.),axis=-1)-radius

        distances = gap(fractions)
        crossings = np.flatnonzero((distances[:-1]>0)&(distances[1:]<=0))
        if not len(crossings):
            return None
        i = crossings[0]
        hit = brentq(gap,fractions[i],fractions[i+1])
        q = back.copy()
        q[driver] += arc*hit
        _,transform = k.fk(q)
        rotation,position = transform[:3,:3],transform[:3,3]
        center_to_ball = local(hit)
        closest = np.clip(center_to_ball,-HEAD_HALF,HEAD_HALF)
        normal = rotation@(center_to_ball-closest)/radius
        contact = position+rotation@(HEAD_CENTER+closest)
        velocity = np.cross(axis,contact-pivot)*np.sign(arc)
        def yaw(vector):
            return math.degrees(math.atan2(vector@side,vector@direction))
        return {'roll_rad':float(roll),'fraction':hit,
                'normal_yaw_error_deg':yaw(normal),'velocity_yaw_error_deg':yaw(velocity),
                'loft_deg':math.degrees(math.asin(np.clip(normal[2],-1.,1.))),
                'shaft_tilt_deg':math.degrees(math.acos(np.clip(abs(rotation[2,2]),0.,1.))),
                'face_contact':bool(center_to_ball[0]>HEAD_HALF[0] and
                                    np.all(np.abs(closest[1:])<HEAD_HALF[1:]-.001)),
                'contact_point_world_m':contact.tolist(),'normal_world':normal.tolist()}

    def acceptable(impact):
        return (impact and impact['face_contact'] and abs(impact['loft_deg'])<=15. and
                abs(impact['velocity_yaw_error_deg'])<=2. and abs(impact['normal_yaw_error_deg'])<=2.)

    original = sol['q'][6]
    initial = sample_at_roll(original)
    if acceptable(initial) and abs(initial['normal_yaw_error_deg'])<.3:
        return sol,initial['fraction'],initial
    low,high = k.limits[6,:2]
    rolls = np.unique(np.clip(original+np.linspace(-.65,.65,15),low+1e-6,high-1e-6))
    measurements = [sample_at_roll(roll) for roll in rolls]
    candidates = [m for m in [initial,*measurements] if acceptable(m)]
    for a,b in zip(measurements,measurements[1:]):
        if not a or not b or abs(a['normal_yaw_error_deg']-b['normal_yaw_error_deg'])>90.:
            continue
        if a['normal_yaw_error_deg']*b['normal_yaw_error_deg']>=0:
            continue
        def yaw_at(roll):
            measured = sample_at_roll(roll)
            if measured is None:
                raise ValueError('Swing lost contact while adjusting roll')
            return measured['normal_yaw_error_deg']
        try:
            root = brentq(yaw_at,a['roll_rad'],b['roll_rad'],xtol=1e-6)
        except ValueError:
            continue
        measured = sample_at_roll(root)
        if acceptable(measured):
            candidates.append(measured)
    if not candidates:
        prior_error = None if initial is None else round(initial['normal_yaw_error_deg'],2)
        raise RuntimeError(f'Cannot align first contact with the target direction (initial yaw error {prior_error} deg)')
    impact = min(candidates,key=lambda m:(abs(m['normal_yaw_error_deg']),abs(m['roll_rad']-original)))
    aligned = dict(sol)
    for name in ('q','back','follow'):
        aligned[name] = sol[name].copy()
        aligned[name][6] = impact['roll_rad']
    return aligned,impact['fraction'],impact


def approach_paths(request,k,sol,minimum_heights):
    ball=np.array(request['ball']);direction=np.array(request['direction']);warm=np.array(request['q'])
    prehit=ball-(request['ball_radius']+request['clearance'])*direction
    def collision_gap(q):
        _,t=k.fk(q);local=t[:3,:3].T@(ball-t[:3,3])-HEAD_CENTER
        closest=np.clip(local,-HEAD_HALF,HEAD_HALF)
        return float(np.linalg.norm(local-closest)-request['ball_radius'])
    # Solve upward continuously from each candidate strike-ready pose.
    # Approach above the ball, then descend, rather than crossing it in a
    # direct joint interpolation from the shipped default pose.
    upward=[sol['q'].copy()];neutral_rotation=k.fk(sol['q'])[1][:3,:3]
    lo=k.limits[:,0];hi=k.limits[:,1]
    initial_lift = [warm]
    if k.head_clearance(warm) < .01:
        start_tip, start_flange = k.fk(warm)
        start_rotation = start_flange[:3,:3]
        for height in np.linspace(.003,.060,20):
            target = start_tip + [0.,0.,height]
            previous = initial_lift[-1]
            def lift_residual(q):
                tip, flange = k.fk(q)
                return np.r_[4*(tip-target), (flange[:3,:3]-start_rotation).ravel(), .002*(q-previous)]
            lifted = least_squares(lift_residual,previous,bounds=(lo,hi),max_nfev=100)
            if np.linalg.norm(lifted.fun[:12]) > .001 or np.max(np.abs(lifted.x-previous)) > .15:
                raise RuntimeError('No continuous upward path from the initial club position.')
            initial_lift.append(lifted.x)
    high_start = initial_lift[-1]
    step=request.get('approach_ik_step_m',.001)
    remaining=iter(sorted(minimum_heights))
    minimum=next(remaining)
    for z in np.linspace(step,.35,round(.35/step)):
        target=prehit+np.array([0.,0.,z]);warm_up=upward[-1]
        def residual(x):
            p,t=k.fk(x)
            rotation_error=sum((np.cross(t[:3,i],neutral_rotation[:,i]) for i in range(3)),start=np.zeros(3))*.5
            return np.r_[4*(p-target),rotation_error,.002*(x-warm_up)]
        result=least_squares(residual,warm_up,bounds=(lo,hi),max_nfev=150,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        qi=result.x
        if np.linalg.norm(result.fun[:6])>.001 or np.max(np.abs(qi-warm_up))>.15:
            raise RuntimeError(f'No continuous approach branch at lift {z}: residual={np.linalg.norm(result.fun[:6])}.')
        upward.append(qi)
        if z>=minimum:
            safe=True
            for f in np.linspace(0,1,81):
                qtest=high_start+(qi-high_start)*f
                if collision_gap(qtest)<.01 or k.head_clearance(qtest)<.01:
                    safe=False;break
            if safe:
                yield float(z),np.array(initial_lift),np.array(upward[::-1])
                minimum=next(remaining,None)
                if minimum is None:return
    raise RuntimeError('No elevated preparation path clears the ball and floor.')


def plan_pose(request,k,aligned,initial_lift,descent):
    sol=aligned[0]
    driver=sol['driver']
    limits=np.minimum(k.limits[:,2],request['joint_speed_limits'])*request['joint_fraction']
    prehit=np.asarray(request['ball'])-(request['ball_radius']+request['clearance'])*np.asarray(request['direction'])
    sol,hit,impact = aligned
    q0=sol['back'];q1=sol['follow'];delta=q1[driver]-q0[driver]
    u_hit=brentq(lambda u:u*u*(3-2*u)-hit,0,1)
    duration=sol['radius']*abs(delta)*6*u_hit*(1-u_hit)/request['impact_speed']
    duration=max(duration,1.5*abs(delta)/limits[driver])
    planned_impact=sol['radius']*abs(delta)*6*u_hit*(1-u_hit)/duration
    warm,high_start=initial_lift[0],initial_lift[-1]
    segments=[];clock=0.
    def add(label,a,b,duration,path=None):
        nonlocal clock
        path=np.array([a,b]) if path is None else path
        max_slope=np.max(np.abs(np.diff(path,axis=0)),axis=0)*(len(path)-1)
        speed_limits=limits
        if request.get('optimize_preparation',False) and label in ('prepare','descent'):
            speed_limits=limits*request.get('preparation_speed_fraction',.65)
        duration=max(duration,float(np.max(1.5*max_slope/speed_limits)))
        segments.append({'label':label,'start':clock,'end':clock+duration,'q_path':path.tolist()});clock+=duration
    optimize=request.get('optimize_preparation',False)
    if len(initial_lift)>1:
        add('prepare',warm,high_start,.45 if optimize else 1.2,path=np.array(initial_lift))
    approach_duration=.9 if optimize else (3.8 if len(initial_lift)>1 else 5.)
    add('prepare',high_start,descent[0],approach_duration)
    add('descent',descent[0],sol['q'],.65 if optimize else 2.5,path=descent)
    add('prehit_hold',sol['q'],sol['q'],.5)
    if 'backswing_acceleration_rad_s2' in request:
        angle=abs(sol['back'][driver]-sol['q'][driver])
        backswing=max(1.875*angle/(.95*limits[driver]),
                      math.sqrt((10/math.sqrt(3))*angle/request['backswing_acceleration_rad_s2']))
        add('backswing',sol['q'],sol['back'],backswing)
        segments[-1]['profile']='quintic'
    else:
        add('backswing',sol['q'],sol['back'],1.5)
    add('back_hold',sol['back'],sol['back'],.4)
    strike_start=clock;add('strike',sol['back'],sol['follow'],duration);strike_end=clock
    return {'driver':driver,'segments':segments,'prehit':prehit.tolist(),'neutral_q':sol['q'].tolist(),
        'swing_axis_world':sol['axis'].tolist(),'swing_pivot_world':sol['pivot'].tolist(),'effective_radius_m':sol['radius'],
        'back_angle_deg':45.,'forward_sweep_deg':90.,'contact_fraction':hit,
        'planned_impact_speed_m_s':planned_impact,'planned_peak_speed_m_s':1.5*abs(delta)*sol['radius']/duration,
        'strike_start':strike_start,'strike_end':strike_end,'impact_time_s':strike_start+u_hit*duration,
        'face_loft_deg':impact['loft_deg'],'planned_contact':impact,'phases':[{'phase':segment['label'],'duration_s':segment['end']-segment['start']}
                    for segment in segments]}


def validate_trajectory(request,k,segments):
    ball=np.asarray(request['ball'])
    def collision_gap(q):
        _,t=k.fk(q);local=t[:3,:3].T@(ball-t[:3,3])-HEAD_CENTER
        closest=np.clip(local,-HEAD_HALF,HEAD_HALF)
        return float(np.linalg.norm(local-closest)-request['ball_radius'])
    # Ground and scene-clearance checks cover preparation as well as the sweep.
    occupied=[]
    layout=request['layout'];config=request['components']
    for placed in layout['components']+layout.get('obstacles',[])+layout.get('distractors',[]):
        box=placed['observed_box_m'];dims=box['size']
        footprint=rectangle(dims[0],dims[1])+placed['translation_xy_m']
        height=box['center_z']+dims[2]/2
        if 'component_type' in placed:
            name=placed['component_type'];p=config['components'][name]['parameters']
            footprint=model(name,p,request['ball_radius'])['footprint']@rotation(placed['geometry_pose_yaw_rad']).T+placed['geometry_pose_xy_m']
            height=p.get('height_m',p.get('side_m',p.get('rise_m',0)+p.get('rail_height_m',0)))
        occupied.append((placed.get('id',placed['name']),footprint,height))
    solids=CourtSolids(config,layout)
    min_ground=1.;max_velocity_ratio=0.
    head=np.array(list(itertools.product([-.0032-.013,-.0032+.013],[.04355-.057,.04355+.057],[.58035-.012,.58035+.012])))
    for seg in segments:
        path=np.array(seg['q_path']);dt=seg['end']-seg['start']
        count=max(3,int(dt*100))
        if 'approach_ik_step_m' in request:
            # Keep the spatial check dense even after shortening the motion.
            slope=np.abs(np.diff(path,axis=0)).max()*(len(path)-1)
            count=max(count,math.ceil(1.875*slope/.01)+1)
        for u in np.linspace(0,1,count):
            q,dq=sample_segment(path,u,dt,seg.get('profile','cubic'))
            p,t=k.fk(q);corners=head@t[:3,:3].T+t[:3,3]
            low=corners.min(axis=0);high=corners.max(axis=0);min_ground=min(min_ground,float(low[2]))
            if low[2]<.001:raise RuntimeError(f'Club head would touch the floor during {seg["label"]}.')
            if seg['label'] in ('prepare','descent') and collision_gap(q)<.001:
                raise RuntimeError('Preparation path would hit the ball before backswing.')
            box=np.array([[[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]]])
            for name,footprint,height in occupied:
                if low[2]<height+.001 and overlap(box,footprint) and solids.intersects(name,t):
                    raise RuntimeError(f'Club {seg["label"]} intersects scene component {name}; u={u:.4f}, head_z=[{low[2]:.4f},{high[2]:.4f}].')
            ratio=float(np.max(np.abs(dq)/np.minimum(k.limits[:,2],request['joint_speed_limits'])))
            max_velocity_ratio=max(max_velocity_ratio,ratio)

    return {'min_head_ground_clearance_m':min_ground,'max_planned_joint_speed_ratio':max_velocity_ratio}


if __name__=='__main__':
    request=json.loads(Path(sys.argv[1]).read_text());result=plan(request)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
    print('WRIST_PLAN_COMPLETE '+json.dumps({k:v for k,v in result.items() if k!='segments'}),flush=True)
