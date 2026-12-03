"""Physical compact court dimensions and a hollow cup with a real bottom."""
from pathlib import Path
import json,math

CONFIG_PATH=Path(__file__).resolve().parents[2]/'config/court_dimensions.json'


def settings(stage=None):
    path=CONFIG_PATH
    if stage is not None:
        version=stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:motionVersion')
        if version and version.Get() in (4,9,10,11):path=path.with_name(f'court_dimensions_v{version.Get()}.json')
    return json.loads(path.read_text())


def base_xy(stage, ball, distance):
    """V4 base behind the ball in world -X; earlier scenes retain world +Y."""
    version=stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:motionVersion')
    offset=(-distance,0.) if version and version.Get() in (4,9,10,11) else (0.,distance)
    return [float(ball[0]+offset[0]),float(ball[1]+offset[1])]


def apply_dimensions(stage):
    from pxr import Sdf
    from golf_demo_gt_policy.scripts.ball_parameters import settings as ball_settings
    cfg=settings(stage);radius=ball_settings()['diameter_m']*cfg['hole_diameter_ball_ratio']/2
    policy=stage.GetPrimAtPath('/World/GolfPolicy')
    values={'greenLength':cfg['length_m'],'greenWidth':cfg['width_m'],'holeRadius':radius,
        'ballX':cfg['ball_xy_m'][0],'ballY':cfg['ball_xy_m'][1],
        'baseBallDistance':cfg['base_ball_distance_m'],'baseYawDegrees':cfg['base_yaw_degrees'],
        'holeXMin':cfg['hole_x_range_m'][0],'holeXMax':cfg['hole_x_range_m'][1],
        'holeYMin':cfg['hole_y_range_m'][0],'holeYMax':cfg['hole_y_range_m'][1]}
    for name,value in values.items():
        policy.CreateAttribute('golf:'+name,Sdf.ValueTypeNames.Double,custom=True).Set(value)
    return cfg


def build_cup(stage,xy,radius):
    from pxr import Gf,UsdGeom,UsdPhysics
    cfg=settings(stage);depth=cfg['cup_depth_m'];thickness=cfg['cup_wall_thickness_m'];n=128
    points=[]
    for r,z in [(radius+thickness,0.),(radius,0.),(radius+thickness,-depth-thickness),(radius,-depth)]:
        points.extend((r*math.cos(2*math.pi*i/n),r*math.sin(2*math.pi*i/n),z) for i in range(n))
    points.extend([(0.,0.,-depth),(0.,0.,-depth-thickness)])
    faces=[]
    def quad(a,b,c,d):faces.extend([(a,b,c),(a,c,d)])
    for i in range(n):
        j=(i+1)%n
        quad(i,j,n+j,n+i)
        quad(i,2*n+i,2*n+j,j)
        quad(n+i,n+j,3*n+j,3*n+i)
        faces.extend([(4*n,3*n+i,3*n+j),(4*n+1,2*n+j,2*n+i)])
    cup=UsdGeom.Mesh.Define(stage,'/World/GolfCup')
    cup.CreatePointsAttr(points);cup.CreateFaceVertexCountsAttr([3]*len(faces))
    cup.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);cup.CreateSubdivisionSchemeAttr('none')
    outer=radius+thickness
    cup.CreateExtentAttr([(-outer,-outer,-depth-thickness),(outer,outer,0.)])
    xf=UsdGeom.Xformable(cup);xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]),float(xy[1]),0.))
    UsdPhysics.CollisionAPI.Apply(cup.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(cup.GetPrim()).CreateApproximationAttr('none')


def green_mesh(stage, center, length, width, radius):
    import numpy as np
    from pxr import UsdGeom,UsdPhysics,UsdShade
    # Rays to all four rectangle edges, including the exact corner directions.
    bounds = ((0., length), (-width/2, width/2))
    angles = list(np.linspace(0, 2*math.pi, 128, endpoint=False))
    angles += [math.atan2(y-center[1], x-center[0]) % (2*math.pi)
               for x, y in [(0.,-width/2), (length,-width/2), (length,width/2), (0.,width/2)]]
    angles = sorted(angles)
    points = []
    for a in angles:
        dx, dy = math.cos(a), math.sin(a)
        candidates = []
        for c, d, (low, high) in zip(center, (dx, dy), bounds):
            if abs(d) > 1e-12:
                candidates.append(((high if d > 0 else low)-c)/d)
        t = min(candidates)
        points += [(center[0]+radius*dx, center[1]+radius*dy, 0),
                   (center[0]+t*dx, center[1]+t*dy, 0)]
    n = len(points)
    points += [(x,y,-.01) for x,y,z in points]
    faces = []
    for i in range(len(angles)):
        a, b = 2*i, 2*((i+1) % len(angles))
        faces += [(a,a+1,b+1), (a,b+1,b),
                  (a+n,b+1+n,a+1+n), (a+n,b+n,b+1+n),
                  (a,b,b+n), (a,b+n,a+n),
                  (a+1,a+1+n,b+1+n), (a+1,b+1+n,b+1)]
    mesh = UsdGeom.Mesh.Define(stage, '/World/RandomGreen')
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr([x for f in faces for x in f])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateExtentAttr([(0.,-width/2,-.01),(length,width/2,0)])
    mesh.CreateDoubleSidedAttr(True)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    # Preserve the old green's bound material, including its exact color.
    source = stage.GetPrimAtPath('/World/Cube_01')
    material, _ = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
