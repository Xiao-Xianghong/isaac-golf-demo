"""Fixed-per-attempt close cameras and metric RGB-D measurements."""
import math

import numpy as np

from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames
from golf_demo_gt_policy.scripts.v10.timing import Measurement, PhaseTracker, door_curve


def gate_geometry(observation):
    """Use frame location and normal inferred by the overview perception."""
    objects = observation['scene']['objects']
    route = observation['route']['components']
    item = next((p for p in route if p['name'] == 'lift_gate'), None)
    if item is None:
        observed = next((p for p in objects if p['name'] == 'lift_gate'), None)
        if observed is None:
            return None
        item = observed['traversals'][0]
    a = np.asarray(item['entry_xy_m'])
    b = np.asarray(item['exit_xy_m'])
    axis = np.asarray(item['entry_direction_xy'])
    return (a+b)/2, axis / np.linalg.norm(axis)


def camera(stage, role, eye, target, width, height, objects):
    from pxr import Gf, UsdGeom

    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1))
    world = view.GetInverse()
    optical = np.array(world).T @ np.diag([1.,-1.,-1.,1.])
    world_to_cam = np.linalg.inv(optical)
    xyz = objects @ world_to_cam[:3,:3].T + world_to_cam[:3,3]
    ratio = max(np.max(np.abs(xyz[:,0]/xyz[:,2])),
                width/height*np.max(np.abs(xyz[:,1]/xyz[:,2]))) * 1.18
    focal = 24.
    h_aperture = 2*focal*ratio
    cam = UsdGeom.Camera.Define(stage, f'/World/GolfV10{role}Camera')
    xf = UsdGeom.Xformable(cam)
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops else xf.AddTransformOp()
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(cam.GetPrim().GetParent())
    op.Set(world*parent.GetInverse())
    cam.CreateFocalLengthAttr().Set(focal)
    cam.CreateHorizontalApertureAttr().Set(h_aperture)
    cam.CreateVerticalApertureAttr().Set(h_aperture*height/width)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(.025, 10.))
    pixels_per_radian = width*focal/h_aperture
    frames = CoordinateFrames({
        'resolution_width_height':[width,height],
        'K':[[pixels_per_radian,0,width/2],[0,pixels_per_radian,height/2],[0,0,1]],
        'T_WC_optical':optical, 'T_WB':np.eye(4),
    })
    return cam.GetPath(), frames


class CameraFeed:
    def __init__(self, stage, role, eye, target, size, corners):
        import omni.replicator.core as rep

        self.width, self.height = size
        path, self.frames = camera(stage, role, eye, target, *size, corners)
        self.product = rep.create.render_product(path, size, name=f'GolfV10{role}')
        self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        self.depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
        self.reference = rep.AnnotatorRegistry.get_annotator('ReferenceTime')
        self.annotators = (self.rgb,self.depth,self.reference)
        for annotator in self.annotators:
            annotator.attach([self.product])
        yy,xx = np.indices((self.height,self.width))
        pixels = np.column_stack((xx.ravel()+.5, yy.ravel()+.5))
        rays = self.frames.backproject(pixels, np.ones(len(pixels)))
        wc = self.frames.matrix('camera','world')
        self.rays = (rays @ wc[:3,:3].T).astype(np.float32).reshape(self.height,self.width,3)
        self.origin = wc[:3,3].astype(np.float32)
        self.tag = None
        self.stamp = -1.

    def read(self, now):
        from isaacsim.core.simulation_manager import SimulationManager

        reference = self.reference.get_data()
        if not isinstance(reference, dict) or not reference.get('referenceTimeDenominator'):
            return None
        tag = (int(reference['referenceTimeNumerator']),int(reference['referenceTimeDenominator']))
        if tag == self.tag:
            return None
        iface = SimulationManager._simulation_manager_interface
        image_time = iface.get_simulation_time_at_time(tag)
        age = max(0., iface.get_simulation_time()-image_time)
        # Sample at up to 30 Hz in simulation time, without counting duplicates.
        stamp = now-age
        if stamp < self.stamp+.030:
            return None
        color = np.asarray(self.rgb.get_data())
        if color.shape != (self.height,self.width,4):
            return None
        depth = np.asarray(self.depth.get_data())
        if depth.size != self.height*self.width:
            return None
        self.tag, self.stamp = tag, stamp
        depth = depth.reshape(self.height,self.width)
        depth = np.where(np.isfinite(depth),depth,np.nan)
        world = depth[...,None]*self.rays + self.origin
        return stamp, color, world

    def close(self):
        for annotator in self.annotators:
            annotator.detach([self.product])
        self.product.destroy()


def gate_measurement(stamp, world, center, axis, params):
    """Find the face of the leaf within the fixed frame, using depth geometry."""
    import cv2

    dx = world[:,:,0]-center[0]
    dy = world[:,:,1]-center[1]
    normal = dx*axis[0]+dy*axis[1]
    across = -dx*axis[1]+dy*axis[0]
    z = world[:,:,2]
    width = params['width_m']
    height = params['door_height_m']
    # Exclude the posts and top beam before fitting the planar leaf face.
    mask = (abs(normal)<params['door_thickness_m']/2+.007) & (abs(across)<width*.475)
    mask &= (z>.006)&(z<params['clear_height_m']-.001)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best = None
    for k in range(1,n):
        u,v,w,h,count = stats[k]
        if count<70 or min(w,h)<5:
            continue
        ys,xs = np.nonzero(labels[v:v+h,u:u+w]==k)
        ys,xs = ys+v,xs+u
        if np.ptp(across[ys,xs]) < width*.60:
            continue
        top = float(np.quantile(z[ys,xs],.99))
        bottom = float(np.quantile(z[ys,xs],.01))
        if not .65*height < top-bottom < 1.20*height:
            continue
        # The ground can hide the lower millimetres of a closed door.
        gap = top-height
        if not params['closed_gap_m']-.009 < gap < params['closed_gap_m']+params['lift_m']+.009:
            continue
        score = abs(top-bottom-height)
        if best is None or score<best[0]:
            best = score, Measurement(stamp,gap,tuple(map(int,(u,v,w,h))),(*map(float,center),gap))
    return best[1] if best else None


class Tracking:
    def __init__(self, stage):
        self.stage = stage
        self.gate = None
        self.gate_feed = None
        self.last_images = {}

    def set_gate(self, geometry, params):
        if geometry is None:
            return
        self.gate_center, self.gate_axis = geometry
        self.params = params
        self.gate = PhaseTracker(params['period_s'],lambda phase: door_curve(phase,params),.005,2.25)
        span = np.array([-self.gate_axis[1],self.gate_axis[0]])
        eye = [*(self.gate_center-.31*self.gate_axis+.04*span),.13]
        target = [*self.gate_center,params['clear_height_m']/2]
        corners = np.array([[*(self.gate_center+x*self.gate_axis+y*span),z]
                            for x in (-.025,.025) for y in (-.07,.07)
                            for z in (-.015,params['clear_height_m']+.025)])
        self.gate_feed = CameraFeed(self.stage,'Gate',eye,target,(384,384),corners)

    def update(self, now):
        if self.gate_feed is None:
            return
        frame = self.gate_feed.read(now)
        if frame is None:
            return
        stamp,color,world = frame
        measured = gate_measurement(stamp,world,self.gate_center,self.gate_axis,self.params)
        self.gate.update(measured)
        self.last_images['gate'] = (stamp,color.copy(),measured)

    def close(self):
        if self.gate_feed:
            self.gate_feed.close()
