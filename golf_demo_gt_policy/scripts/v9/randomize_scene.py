"""Compact v2 green, connected modules/reflections and direct-line obstacles."""
import json
import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from golf_demo_gt_policy.scripts.configure_preputt_motion import author_default_link_transforms


from golf_demo_gt_policy.scripts.v9.compact_court import green_mesh


def randomize_scene(stage, episode=0):
    import omni.timeline
    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError('Random layout must be prepared while the timeline is stopped')
    from golf_demo_gt_policy.scripts.v9.compact_court import apply_dimensions,build_cup,base_xy
    apply_dimensions(stage)
    config = stage.GetPrimAtPath('/World/GolfPolicy')
    get = lambda name: config.GetAttribute('golf:'+name).Get()
    seed = int(get('randomSeed'))
    rng = np.random.default_rng(None if seed < 0 else seed+episode)
    length, width = float(get('greenLength')), float(get('greenWidth'))
    radius = float(get('holeRadius'))
    ball = np.array([float(get('ballX')), float(get('ballY'))])
    base = np.array(base_xy(stage,ball,float(get('baseBallDistance'))))
    base_yaw = math.radians(float(get('baseYawDegrees')))
    robot = stage.GetPrimAtPath('/World/flexiv_rizon4')
    base_z = float(robot.GetAttribute('xformOp:translate').Get()[2])
    sphere = stage.GetPrimAtPath('/World/Sphere')
    from golf_demo_gt_policy.scripts.ball_parameters import apply as apply_ball
    apply_ball(stage)
    ball_radius = float(sphere.GetAttribute('radius').Get()*sphere.GetAttribute('xformOp:scale').Get()[0])
    from golf_demo_gt_policy.scripts.v9 import court_settings
    from golf_demo_gt_policy.scripts.v9.dynamic_gate_layout import sample_ball_layout, sample_dynamic_layout
    from golf_demo_gt_policy.scripts.v9.court_scene import place_components,write_layout_preview
    court_config=court_settings.settings()
    bounds=[[0.,-width/2],[length,width/2]]
    layout_args=(court_config,rng,ball,base,bounds,
        [[get('holeXMin'),get('holeYMin')],[get('holeXMax'),get('holeYMax')]],ball_radius,radius)
    incoming = None
    if get('motionVersion') == 11:
        from golf_demo_gt_policy.scripts.v9.court_layout import sample_layout
        from golf_demo_gt_policy.scripts.v9.manual_controls import settings
        from golf_demo_gt_policy.scripts.v11.incoming_ball import minimum_start_distance, sample_start

        controls=settings()
        speed=controls['incoming_ball_speed_m_s']
        angle=controls['incoming_ball_angle_deg']
        initial_gap=max(.25,minimum_start_distance(speed)*math.cos(math.radians(angle))+.055)
        for _ in range(12):
            court_layout=sample_layout(*layout_args,minimum_initial_gap=initial_gap)
            incoming=sample_start(court_layout,court_config,rng,np.r_[ball,ball_radius],
                                  ball_radius,speed,bounds,radius,angle)
            if incoming is not None:
                break
        else:
            raise RuntimeError(f'No clear incoming ball lane for {angle:g} degrees at {speed:g} m/s.')
    else:
        sample_layout = sample_dynamic_layout if 'lift_gate' in court_config['components'] else sample_ball_layout
        court_layout=sample_layout(*layout_args)
    court_layout['hole_radius_m']=radius
    hole=np.array(court_layout['hole_xy'])
    delta = hole-ball
    distance = float(np.linalg.norm(delta))
    direction = delta/distance
    # Environment creation does not pre-solve or export any target-specific IK.
    config.RemoveProperty('golf:hoverJointSeed')
    green_mesh(stage, hole, length, width, radius)
    build_cup(stage,hole,radius)
    sphere = stage.GetPrimAtPath('/World/Sphere')
    # Physical radius and mass are configured above; preserve the ball material.
    scale = sphere.GetAttribute('xformOp:scale').Get()
    ball_radius = float(sphere.GetAttribute('radius').Get()*scale[0])
    sphere.GetAttribute('xformOp:translate').Set(Gf.Vec3d(float(ball[0]),float(ball[1]),ball_radius))
    body = UsdPhysics.RigidBodyAPI(sphere)
    body.CreateKinematicEnabledAttr(False)
    body.CreateVelocityAttr(Gf.Vec3f(0))
    body.CreateAngularVelocityAttr(Gf.Vec3f(0))
    robot = stage.GetPrimAtPath('/World/flexiv_rizon4')
    z = robot.GetAttribute('xformOp:translate').Get()[2]
    robot.GetAttribute('xformOp:translate').Set(Gf.Vec3d(float(base[0]),float(base[1]),z))
    yaw = Gf.Rotation(Gf.Vec3d.ZAxis(), math.degrees(base_yaw)).GetQuat()
    robot.GetAttribute('xformOp:orient').Set(yaw)
    author_default_link_transforms(stage)
    # Keep payloads, collision shapes and the existing fixed joint intact.
    # Reloading the tool payload on a repeated Play invalidates PhysX views.
    cache = UsdGeom.XformCache()
    mount = Gf.Matrix4d(1)
    mount.SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(),180))
    flange = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/flexiv_rizon4/flange'))
    putter = stage.GetPrimAtPath('/World/golf_putter')
    parent = cache.GetLocalToWorldTransform(putter.GetParent())
    local = mount*flange*parent.GetInverse()
    # PhysX normalizes matrix xforms into translate/orient when starting.
    transform = Gf.Transform(local)
    for op in UsdGeom.Xformable(putter).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
            op.Set(local)
        elif op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(transform.GetTranslation())
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            q = transform.GetRotation().GetQuat()
            op.Set(Gf.Quatf(q) if op.GetPrecision()==UsdGeom.XformOp.PrecisionFloat else q)
    result = dict(seed=seed, episode=episode, hole_xy=hole.tolist(), ball_xy=ball.tolist(),
                  base_xy=base.tolist(), yaw_rad=base_yaw,
                  base_ball_distance=float(np.linalg.norm(base-ball)),
                  ball_hole_distance=distance, shot_angle_rad=math.atan2(direction[1], direction[0]),
                  green_length=length, green_width=width,
                  green_bounds=[[0., -width/2], [length, width/2]],
                  hole_diameter=radius*2, ball_radius=ball_radius)
    from golf_demo_gt_policy.scripts.v9.manual_controls import apply
    result['manual_controls']=apply(stage)
    place_components(stage,court_layout,court_config)
    from golf_demo_gt_policy.scripts.contact_physics import apply as apply_contact_physics
    result['simulation_physics']=apply_contact_physics(stage)
    preview_version = 11 if get('motionVersion') == 11 else 9
    write_layout_preview(court_layout,episode,length,width,court_config,preview_version)
    if incoming is not None:
        result['incoming_ball']=incoming
    result['court_layout']=court_layout
    result['sampling_attempts']=court_layout['sampling_attempts']
    config.CreateAttribute('golf:lastLayout', Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(result))
    print('[GolfRandom] LAYOUT '+json.dumps(result), flush=True)
    return result


def capture_initial_layout(stage):
    """Capture one complete stopped layout, before PhysX takes its snapshot."""
    snapshot = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (path.startswith('/World/flexiv_rizon4') or path.startswith('/World/golf_putter')
                or path.startswith('/World/CourtComponents')
                or path in ('/World/Sphere', '/World/GolfCup', '/World/RandomGreen')):
            for attr in prim.GetAttributes():
                name = attr.GetName()
                if (name.startswith('xformOp') or name in ('points','faceVertexCounts','faceVertexIndices',
                        'extent','physics:velocity','physics:angularVelocity','physics:kinematicEnabled','physxRigidBody:enableCCD')):
                    value = attr.Get()
                    if value is not None:
                        snapshot[str(attr.GetPath())] = (attr.GetTypeName(), attr.IsCustom(), value)
    return snapshot


def restore_initial_layout(stage, snapshot):
    """Run after PhysX's Stop restoration, so static and rigid prims agree."""
    # Articulation initialization replaces matrix ops with translate/orient
    # and can change quaternion precision. Restore authored op types as well
    # as values; xformOpOrder in the snapshot selects the original ops.
    for path, (value_type, custom, value) in snapshot.items():
        property_path=Sdf.Path(path);prim=stage.GetPrimAtPath(property_path.GetPrimPath())
        attr=stage.GetAttributeAtPath(path)
        if attr and attr.GetTypeName()!=value_type:
            prim.RemoveProperty(property_path.name);attr=None
        if not attr:attr=prim.CreateAttribute(property_path.name,value_type,custom=custom)
        attr.Set(value)


def configure_random_scene(stage):
    from golf_demo_gt_policy.scripts.v9.compact_court import apply_dimensions
    apply_dimensions(stage)
    config = stage.GetPrimAtPath('/World/GolfPolicy')
    config.CreateAttribute('golf:randomSeed',Sdf.ValueTypeNames.Int,custom=True).Set(-1)
    for path in ['/World/Cube_01','/World/Cube_02','/World/Cube_03','/World/Cube_04']:
        stage.GetPrimAtPath(path).SetActive(False)
    randomize_scene(stage)
