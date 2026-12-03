"""Physical ball dimensions/mass, applied before each stopped layout build."""
from pathlib import Path
import json

CONFIG_PATH=Path(__file__).resolve().parents[1]/'config/ball.json'


def settings():
    return json.loads(CONFIG_PATH.read_text())


def apply(stage):
    from pxr import Gf,UsdPhysics,UsdGeom
    config=settings();radius=config['diameter_m']/2;mass=config['mass_kg']
    sphere=stage.GetPrimAtPath('/World/Sphere')
    sphere.GetAttribute('radius').Set(radius)
    UsdGeom.Sphere(sphere).CreateExtentAttr([Gf.Vec3f(-radius),Gf.Vec3f(radius)])
    scale=sphere.GetAttribute('xformOp:scale')
    scale.Set(type(scale.Get())(1.,1.,1.))
    body=UsdPhysics.MassAPI.Apply(sphere)
    body.CreateMassAttr(mass)
    body.CreateDensityAttr(0.)
    body.CreateCenterOfMassAttr(Gf.Vec3f(0.))
    body.CreateDiagonalInertiaAttr(Gf.Vec3f(.4*mass*radius*radius))
    body.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    return config
