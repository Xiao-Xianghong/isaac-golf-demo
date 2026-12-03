"""Numerical resolution for 42.67mm balls and 4.267mm lane side clearance.

Contact offset is a solver tolerance, not a change to physical geometry.
Materials, masses, gravity, joint limits and applied forces are untouched.
"""
from pathlib import Path
import json

CONFIG_PATH=Path(__file__).resolve().parents[1]/'config/simulation_physics.json'


def apply(stage):
    from pxr import Usd,UsdPhysics,Sdf
    cfg=json.loads(CONFIG_PATH.read_text())
    scene=next(prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene))
    scene.AddAppliedSchema('PhysxSceneAPI')
    scene.CreateAttribute('physxScene:timeStepsPerSecond',Sdf.ValueTypeNames.UInt).Set(cfg['physics_hz'])
    scene.CreateAttribute('physxScene:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
    for path in ['/World/Sphere','/World/RandomGreen','/World/GolfCup',
                 '/World/CourtComponents','/World/golf_putter']:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.AddAppliedSchema('PhysxCollisionAPI')
                prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(cfg['contact_offset_m'])
                prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(cfg['rest_offset_m'])
    sphere=stage.GetPrimAtPath('/World/Sphere');sphere.AddAppliedSchema('PhysxRigidBodyAPI')
    sphere.CreateAttribute('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
    stage.GetPrimAtPath('/World/GolfPolicy').CreateAttribute(
        'golf:simulationPhysics',Sdf.ValueTypeNames.String,custom=True).Set(json.dumps(cfg))
    return cfg
