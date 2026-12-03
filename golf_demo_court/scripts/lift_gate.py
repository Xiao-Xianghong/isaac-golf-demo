"""Metric lift gate: static frame, physically driven prismatic door, no sill."""
import json
import math
import os
from pathlib import Path

DEFAULT = {
    'enabled': True,
    'parameters': {'width_m': .051204, 'depth_m': .03, 'post_thickness_m': .012,
                   'clear_height_m': .14, 'door_height_m': .055, 'door_thickness_m': .008,
                   'closed_gap_m': .001, 'lift_m': .075,
                   'period_s': 4.4, 'open_fraction': 2/4.4, 'closed_fraction': 2/4.4,
                   'phase_offset_s': 0., 'door_mass_kg': .2, 'drive_stiffness': 2000.,
                   'drive_damping': 40., 'max_force_n': 50.},
    'physics': {'static_friction': .5, 'dynamic_friction': .5, 'restitution': .1},
    'placement': 'route_gaps',
}


def validate(p, ball_diameter=.04267):
    for key, value in p.items():
        if not math.isfinite(value):
            raise ValueError('Lift gate: ' + key + ' must be finite')
        if key != 'phase_offset_s' and (value < 0 or (value == 0 and key not in ('closed_gap_m', 'open_fraction', 'closed_fraction'))):
            raise ValueError('Lift gate: ' + key + ' has an invalid value')
    if p['width_m'] < ball_diameter + .004:
        raise ValueError('Lift gate opening must exceed ball diameter by at least 4mm')
    if p['closed_gap_m'] >= ball_diameter:
        raise ValueError('Closed gate must block the ball')
    if p['closed_gap_m'] + p['lift_m'] < ball_diameter + .004:
        raise ValueError('Raised gate must clear the ball by at least 4mm')
    if p['closed_gap_m'] + p['lift_m'] + p['door_height_m'] > p['clear_height_m'] - .001:
        raise ValueError('Door at full lift must fit below the top beam (1mm clearance)')
    if p['door_thickness_m'] > p['depth_m'] or p['width_m'] <= .002:
        raise ValueError('Door must fit inside the frame')
    if p['open_fraction'] + p['closed_fraction'] >= 1:
        raise ValueError('Open and closed hold fractions must sum to less than 1')
    return p


def motion(t, p):
    """Open hold -> smooth close -> closed hold -> smooth open; simulation seconds."""
    phase = ((t + p['phase_offset_s']) / p['period_s']) % 1.
    open_end = p['open_fraction']
    ramp = (1 - p['open_fraction'] - p['closed_fraction']) / 2
    close_end = open_end + ramp
    closed_end = close_end + p['closed_fraction']
    if phase < open_end:
        u, state = 1., 'open'
    elif phase < close_end:
        a = (phase - open_end) / ramp
        u, state = 1 - (3*a*a - 2*a*a*a), 'closing'
    elif phase < closed_end:
        u, state = 0., 'closed'
    else:
        a = (phase - closed_end) / ramp
        u, state = 3*a*a - 2*a*a*a, 'opening'
    return u * p['lift_m'], state


def frame_boxes(p):
    """(name, center, size); local +X is passage direction, local +Y spans door."""
    w, d, s, h = (p[k] for k in ['width_m', 'depth_m', 'post_thickness_m', 'clear_height_m'])
    return [('LeftPost', (0, (w+s)/2, (h+s)/2), (d, s, h+s)),
            ('RightPost', (0, -(w+s)/2, (h+s)/2), (d, s, h+s)),
            ('TopBeam', (0, 0, h+s/2), (d, w+2*s, s))]


def author_gate(stage, path, entry, xy=(0., 0.), yaw=0., attach_behavior=True):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    p = validate(entry['parameters'])
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*xy, 0.))
    root.AddRotateZOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(math.degrees(yaw))
    prim = root.GetPrim()
    prim.CreateAttribute('court:componentType', Sdf.ValueTypeNames.Token, custom=True).Set('lift_gate')
    prim.CreateAttribute('court:role', Sdf.ValueTypeNames.Token, custom=True).Set('dynamic_gate')
    prim.CreateAttribute('court:parameters', Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(entry))
    # Editable per-asset parameters also appear individually in Property.
    for key, value in p.items():
        prim.CreateAttribute('gate:'+key, Sdf.ValueTypeNames.Double, custom=True).Set(value)
    mat = UsdShade.Material.Define(stage, path+'/Looks/Contact')
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(entry['physics']['static_friction'])
    api.CreateDynamicFrictionAttr(entry['physics']['dynamic_friction'])
    api.CreateRestitutionAttr(entry['physics']['restitution'])

    def box(name, center, size, color):
        cube = UsdGeom.Cube.Define(stage, path+'/'+name)
        cube.CreateSizeAttr(1.)
        cube.CreateExtentAttr([(-.5, -.5, -.5), (.5, .5, .5)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        body = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(body)
        body.AddAppliedSchema('PhysxCollisionAPI')
        body.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.0001)
        body.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(body).Bind(mat, materialPurpose='physics')
        return cube

    frame = UsdGeom.Xform.Define(stage, path+'/Frame')
    UsdPhysics.RigidBodyAPI.Apply(frame.GetPrim()).CreateKinematicEnabledAttr(True)
    for name, center, size in frame_boxes(p):
        box('Frame/'+name, center, size, (.08, .40, .85))
    opening, _ = motion(0., p)
    door_z = p['closed_gap_m'] + opening + p['door_height_m']/2
    door = UsdGeom.Xform.Define(stage, path+'/Door')
    door.AddTranslateOp().Set(Gf.Vec3d(0, 0, door_z))
    box('Door/Leaf', (0, 0, 0), (p['door_thickness_m'], p['width_m']-.002, p['door_height_m']), (.94, .64, .055))
    body = UsdPhysics.RigidBodyAPI.Apply(door.GetPrim())
    body.CreateKinematicEnabledAttr(False)
    mass = UsdPhysics.MassAPI.Apply(door.GetPrim()); mass.CreateMassAttr(p['door_mass_kg'])
    door.GetPrim().AddAppliedSchema('PhysxRigidBodyAPI')
    door.GetPrim().CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(True)
    joint = UsdPhysics.PrismaticJoint.Define(stage, path+'/LiftJoint')
    joint.CreateBody0Rel().SetTargets([frame.GetPath()])
    joint.CreateBody1Rel().SetTargets([door.GetPath()])
    joint.CreateAxisAttr('Z')
    # The frame is a fixed kinematic anchor, so USD references can be placed
    # and rotated without leaving a constraint attached to the old world point.
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, p['closed_gap_m']+p['door_height_m']/2))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.))
    joint.CreateLowerLimitAttr(0.); joint.CreateUpperLimitAttr(p['lift_m'])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'linear')
    drive.CreateTypeAttr('force'); drive.CreateStiffnessAttr(p['drive_stiffness'])
    drive.CreateDampingAttr(p['drive_damping']); drive.CreateMaxForceAttr(p['max_force_n'])
    drive.CreateTargetPositionAttr(opening)
    if attach_behavior:
        script = Path(__file__).with_name('lift_gate_behavior.py').resolve()
        origin = Path(stage.GetRootLayer().realPath).parent
        prim.AddAppliedSchema('OmniScriptingAPI')
        prim.CreateAttribute('omni:scripting:scripts', Sdf.ValueTypeNames.AssetArray).Set(
            Sdf.AssetPathArray([Sdf.AssetPath(str(script) if stage.GetRootLayer().anonymous else os.path.relpath(script, origin))]))
    return root
