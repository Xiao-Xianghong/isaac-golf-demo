"""Attach the golf putter rigid body to the loaded Rizon4 flange.

Run this file from Isaac Sim's Script Editor while the copied scene is open.
The putter asset origin and ``Frames/MountFrame`` are the same point, so the
script aligns that point with the robot flange and authors one fixed joint.
"""

from __future__ import annotations

import math

import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics


ROBOT_PATH = Sdf.Path("/World/flexiv_rizon4")
FLANGE_PATH = ROBOT_PATH.AppendChild("flange")
PUTTER_PATH = Sdf.Path("/World/golf_putter")
MOUNT_FRAME_PATH = PUTTER_PATH.AppendPath("Frames/MountFrame")
JOINT_PATH = PUTTER_PATH.AppendChild("FixedJoint")
PUTTER_PAYLOAD = "../assets/golf_putter/golf_putter.usd"
TOOL_MOUNT_ROTATION_DEG = 180.0


def _require_prim(stage: Usd.Stage, path: Sdf.Path) -> Usd.Prim:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise RuntimeError(f"Required prim is missing or its payload is not loaded: {path}")
    return prim


def _relative_transform(child_world: Gf.Matrix4d, parent_world: Gf.Matrix4d) -> Gf.Matrix4d:
    # Gf matrices use row-vector composition: local * parent_world = child_world.
    return child_world * parent_world.GetInverse()


def _joint_pose(matrix: Gf.Matrix4d) -> tuple[Gf.Vec3f, Gf.Quatf]:
    transform = Gf.Transform(matrix)
    translation = transform.GetTranslation()
    quat = transform.GetRotation().GetQuat()
    imaginary = quat.GetImaginary()
    return (
        Gf.Vec3f(float(translation[0]), float(translation[1]), float(translation[2])),
        Gf.Quatf(
            float(quat.GetReal()),
            Gf.Vec3f(float(imaginary[0]), float(imaginary[1]), float(imaginary[2])),
        ),
    )


def _matrix_max_error(a: Gf.Matrix4d, b: Gf.Matrix4d) -> float:
    return max(abs(float(a[row][column] - b[row][column])) for row in range(4) for column in range(4))


def _use_local_putter_payload(stage: Usd.Stage) -> None:
    putter = _require_prim(stage, PUTTER_PATH)
    payloads = putter.GetPayloads()
    payloads.ClearPayloads()
    payloads.AddPayload(PUTTER_PAYLOAD)


def attach_putter_to_flange(stage: Usd.Stage | None = None, save: bool = True) -> dict[str, str]:
    stage = stage or omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open")

    timeline = omni.timeline.get_timeline_interface()
    if timeline.is_playing():
        timeline.stop()

    _use_local_putter_payload(stage)
    flange = _require_prim(stage, FLANGE_PATH)
    terminal_body = flange
    putter = _require_prim(stage, PUTTER_PATH)
    mount_frame = _require_prim(stage, MOUNT_FRAME_PATH)

    if not putter.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"Putter root is not a rigid body: {PUTTER_PATH}")
    if not terminal_body.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"Rizon4 flange is not a rigid body: {FLANGE_PATH}")

    collision_paths = (
        PUTTER_PATH.AppendPath("Colliders/MountCollider"),
        PUTTER_PATH.AppendPath("Colliders/ShaftCollider"),
        PUTTER_PATH.AppendPath("Colliders/HeadCollider"),
    )
    for path in collision_paths:
        collider = _require_prim(stage, path)
        if not collider.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError(f"Putter collider lacks PhysicsCollisionAPI: {path}")
        UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr().Set(True)

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    flange_world = cache.GetLocalToWorldTransform(flange)
    parent_world = cache.GetLocalToWorldTransform(putter.GetParent())
    tool_mount = Gf.Matrix4d(1.0)
    # The CAD shaft extends along tool -Z. Flip it to flange +Z so the
    # shaft extends outward from the mounting surface instead of into the arm.
    tool_mount.SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), TOOL_MOUNT_ROTATION_DEG))
    desired_putter_world = tool_mount * flange_world
    putter_local = _relative_transform(desired_putter_world, parent_world)

    putter_xform = UsdGeom.Xformable(putter)
    putter_xform.ClearXformOpOrder()
    putter_xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(putter_local)

    # A fixed joint suppresses collision only between the two connected bodies.
    # The putter's child colliders remain active against the ball and environment.
    if stage.GetPrimAtPath(JOINT_PATH):
        stage.RemovePrim(JOINT_PATH)
    joint = UsdPhysics.FixedJoint.Define(stage, JOINT_PATH)
    joint.CreateBody0Rel().SetTargets([terminal_body.GetPath()])
    joint.CreateBody1Rel().SetTargets([PUTTER_PATH])
    joint.CreateCollisionEnabledAttr().Set(False)
    joint.CreateExcludeFromArticulationAttr().Set(False)
    joint.CreateBreakForceAttr().Set(3.402823466e38)
    joint.CreateBreakTorqueAttr().Set(3.402823466e38)

    local_pos1, local_rot1 = _joint_pose(tool_mount.GetInverse())
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
    joint.CreateLocalPos1Attr().Set(local_pos1)
    joint.CreateLocalRot1Attr().Set(local_rot1)

    putter_api = PhysxSchema.PhysxRigidBodyAPI.Apply(putter)
    putter_api.CreateEnableCCDAttr().Set(True)
    putter_api.CreateSolverPositionIterationCountAttr().Set(32)
    putter_api.CreateSolverVelocityIterationCountAttr().Set(8)

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    aligned_mount_world = cache.GetLocalToWorldTransform(mount_frame)
    alignment_error = _matrix_max_error(desired_putter_world, aligned_mount_world)
    if not math.isfinite(alignment_error) or alignment_error > 1e-5:
        raise RuntimeError(f"MountFrame/flange alignment failed: max matrix error={alignment_error}")

    if save:
        if not stage.GetRootLayer().Save():
            raise RuntimeError(f"Failed to save stage: {stage.GetRootLayer().identifier}")

    result = {
        "stage": stage.GetRootLayer().identifier,
        "terminal_body": str(terminal_body.GetPath()),
        "joint": str(JOINT_PATH),
        "alignment_error": f"{alignment_error:.3e}",
        "putter_ccd": "enabled",
        "tool_mount_rotation": f"{TOOL_MOUNT_ROTATION_DEG:.1f} deg about flange Y; shaft extends along flange +Z",
        "connected_body_collision": "disabled",
        "putter_environment_collision": "enabled",
    }
    print("Golf putter attachment complete:")
    for key, value in result.items():
        print(f"  {key}: {value}")
    return result


if __name__ == "__main__":
    attach_putter_to_flange()
