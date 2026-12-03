"""Configure the copied scene to move from a default pose to the pre-hit pose.

Run from Isaac Sim's Script Editor with the copied scene open. The motion is
stored as time-sampled articulation drive targets, so the Play button is enough
to run it afterward.
"""

from __future__ import annotations

import math

import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from golf_demo_gt_policy.scripts.attach_putter_to_flange import attach_putter_to_flange


ROBOT_PATH = Sdf.Path("/World/flexiv_rizon4")
BALL_PATH = Sdf.Path("/World/Sphere")
IMPACT_FRAME_PATH = Sdf.Path("/World/golf_putter/Frames/ImpactFrame")

DEFAULT_Q_RAD = (0.0, -0.5, 0.0002, 0.5, 0.0, 0.0, 0.0)
PREHIT_Q_RAD = (
    -1.4985908018,
    -0.0603471654,
    0.2427325778,
    2.3379363725,
    -0.0206244471,
    3.9669686676,
    1.2410200962,
)

JOINT_PATHS = (
    ROBOT_PATH.AppendPath("base_link/joint1"),
    ROBOT_PATH.AppendPath("link1/joint2"),
    ROBOT_PATH.AppendPath("link2/joint3"),
    ROBOT_PATH.AppendPath("link3/joint4"),
    ROBOT_PATH.AppendPath("link4/joint5"),
    ROBOT_PATH.AppendPath("link5/joint6"),
    ROBOT_PATH.AppendPath("link6/joint7"),
)

START_TIME = 0.0
MOVE_START_TIME = 30.0
PREHIT_TIME = 180.0
END_TIME = 240.0


def _require_prim(stage: Usd.Stage, path: Sdf.Path) -> Usd.Prim:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise RuntimeError(f"Required prim is missing or payload is not loaded: {path}")
    return prim


def _joint_frame(joint, index: int) -> Gf.Matrix4d:
    position = getattr(joint, f"GetLocalPos{index}Attr")().Get()
    orientation = getattr(joint, f"GetLocalRot{index}Attr")().Get()
    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(orientation))
    matrix.SetTranslateOnly(Gf.Vec3d(position))
    return matrix


def author_default_link_transforms(stage: Usd.Stage) -> None:
    """Make the stopped USD pose match the articulation's initial joint state.

    PhysX consumes joint states on Play; USD does not run forward kinematics
    while stopped. Author each body's transform from the same joint frames and
    joint angles, including the fixed link7-to-flange joint.
    """
    policy = stage.GetPrimAtPath("/World/GolfPolicy")
    initial_pose = policy.GetAttribute("golf:initialJointPositionsRad") if policy else None
    angles = initial_pose.Get() if initial_pose else DEFAULT_Q_RAD
    joints = list(zip(JOINT_PATHS, angles))
    joints.append((ROBOT_PATH.AppendPath("link7/link7_to_flange"), 0.0))
    for path, angle in joints:
        joint = UsdPhysics.Joint(_require_prim(stage, path))
        body0_paths = joint.GetBody0Rel().GetTargets()
        body1_paths = joint.GetBody1Rel().GetTargets()
        if len(body0_paths) != 1 or len(body1_paths) != 1:
            raise RuntimeError(
                f"Robot joint body data is missing at {path}. The Rizon4 robot payload "
                "is not fully loaded; check the robot asset path and reopen the scene.")
        body0 = _require_prim(stage, body0_paths[0])
        body1 = _require_prim(stage, body1_paths[0])
        cache = UsdGeom.XformCache()
        rotation = Gf.Matrix4d(1.0)
        if joint.GetPrim().IsA(UsdPhysics.RevoluteJoint):
            axis = UsdPhysics.RevoluteJoint(joint.GetPrim()).GetAxisAttr().Get()
            direction = {"X": Gf.Vec3d.XAxis(), "Y": Gf.Vec3d.YAxis(), "Z": Gf.Vec3d.ZAxis()}[axis]
            rotation.SetRotate(Gf.Rotation(direction, math.degrees(angle)))
        world = (
            _joint_frame(joint, 1).GetInverse()
            * rotation
            * _joint_frame(joint, 0)
            * cache.GetLocalToWorldTransform(body0)
        )
        local = world * cache.GetLocalToWorldTransform(body1.GetParent()).GetInverse()
        xform = UsdGeom.Xformable(body1)
        xform.ClearXformOpOrder()
        # Explicit transform also overrides old captured/simulated link poses.
        transform = body1.GetAttribute("xformOp:transform")
        if transform:
            transform.Clear()
        xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(local)


def configure_preputt_motion(stage: Usd.Stage | None = None, save: bool = True) -> dict[str, str]:
    stage = stage or omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open")

    timeline = omni.timeline.get_timeline_interface()
    if timeline.is_playing():
        timeline.stop()

    ball = _require_prim(stage, BALL_PATH)
    _require_prim(stage, IMPACT_FRAME_PATH)
    author_default_link_transforms(stage)
    attach_putter_to_flange(stage=stage, save=False)

    # The authored sphere has radius 0.5 and scale 0.15, hence a 0.075 m
    # physical radius. Start it tangent to the z=0 ground so the requested
    # relative impact offset remains valid after playback begins.
    ball_translate = ball.GetAttribute("xformOp:translate")
    if not ball_translate:
        raise RuntimeError(f"Ball has no xformOp:translate: {BALL_PATH}")
    old_ball_position = ball_translate.Get()
    ball_translate.Set((float(old_ball_position[0]), float(old_ball_position[1]), 0.075))
    UsdPhysics.RigidBodyAPI(ball).CreateKinematicEnabledAttr().Set(True)

    default_deg = tuple(math.degrees(value) for value in DEFAULT_Q_RAD)
    prehit_deg = tuple(math.degrees(value) for value in PREHIT_Q_RAD)

    for path, q_default, q_prehit in zip(JOINT_PATHS, default_deg, prehit_deg):
        prim = _require_prim(stage, path)
        joint = UsdPhysics.RevoluteJoint(prim)
        if not joint:
            raise RuntimeError(f"Expected a revolute joint: {path}")

        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            raise RuntimeError(f"Joint has no angular drive: {path}")
        target = drive.CreateTargetPositionAttr()
        target.Clear()
        target.Set(float(q_default))
        target.Set(float(q_default), Usd.TimeCode(START_TIME))
        target.Set(float(q_default), Usd.TimeCode(MOVE_START_TIME))
        target.Set(float(q_prehit), Usd.TimeCode(PREHIT_TIME))
        target.Set(float(q_prehit), Usd.TimeCode(END_TIME))

        state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
        state.CreatePositionAttr().Set(float(q_default))
        state.CreateVelocityAttr().Set(0.0)

    stage.SetStartTimeCode(START_TIME)
    stage.SetEndTimeCode(END_TIME)
    stage.SetTimeCodesPerSecond(60.0)
    stage.SetInterpolationType(Usd.InterpolationTypeLinear)

    # Store the geometric contract next to the robot for inspection in the GUI.
    robot = _require_prim(stage, ROBOT_PATH)
    robot.CreateAttribute("golf:ballPath", Sdf.ValueTypeNames.String, custom=True).Set(str(BALL_PATH))
    robot.CreateAttribute("golf:impactFramePath", Sdf.ValueTypeNames.String, custom=True).Set(
        str(IMPACT_FRAME_PATH)
    )
    robot.CreateAttribute("golf:preHitOffset", Sdf.ValueTypeNames.Double3, custom=True).Set((-0.02, 0.0, 0.0))
    robot.CreateAttribute("golf:motionInterval", Sdf.ValueTypeNames.Double2, custom=True).Set(
        (MOVE_START_TIME, PREHIT_TIME)
    )

    if save and not stage.GetRootLayer().Save():
        raise RuntimeError(f"Failed to save stage: {stage.GetRootLayer().identifier}")

    timeline.set_start_time(START_TIME / stage.GetTimeCodesPerSecond())
    timeline.set_end_time(END_TIME / stage.GetTimeCodesPerSecond())
    timeline.set_current_time(START_TIME / stage.GetTimeCodesPerSecond())

    result = {
        "stage": stage.GetRootLayer().identifier,
        "motion": f"default hold {START_TIME:.0f}-{MOVE_START_TIME:.0f}, move to pre-hit by {PREHIT_TIME:.0f}",
        "prehit_offset": "(-0.02, 0.0, 0.0) m from /World/Sphere",
        "tool_rotation": "180 deg about flange Y; shaft extends along flange +Z",
        "joint_animation": "7/7 drives authored",
    }
    print("Golf pre-hit motion configured:")
    for key, value in result.items():
        print(f"  {key}: {value}")
    return result


if __name__ == "__main__":
    configure_preputt_motion()
