"""Place and release a free rolling ball on a clear route to the tee."""
import numpy as np

from golf_demo_gt_policy.scripts.v9.court_layout import model, point_distances, rotation


MAX_START_DISTANCE = .90


def minimum_start_distance(speed):
    return max(.21,speed*.70)


def route_angle_deg(tee_to_start, shot_direction):
    """Angle between the two lines, independent of travel direction."""
    a,b = np.asarray(tee_to_start)[:2],np.asarray(shot_direction)[:2]
    cosine=abs(float(a@b))/(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cosine,0.,1.))))


def sample_start(layout, config, rng, tee, radius, speed, bounds, hole_radius, angle_deg):
    static = layout['components'] + layout['obstacles'] + layout['distractors']
    components = config['components']
    footprints = [
        model(o['name'], components[o['name']]['parameters'], radius)['footprint']
        @ rotation(o['yaw_rad']).T + o['translation_xy_m']
        for o in static
    ]
    low, high = np.asarray(bounds)
    hole = np.asarray(layout['hole_xy'])
    minimum = minimum_start_distance(speed)
    route = np.asarray(layout['route_xy'])
    offsets = route[1:]-tee[:2]
    forward = next(offset for offset in offsets if np.linalg.norm(offset)>1e-6)
    forward = forward / np.linalg.norm(forward)
    for side in rng.permutation([-1,1]) if angle_deg else (0,):
        ray = rotation(np.radians(side*angle_deg)) @ forward
        # Cap the launch distance at the court edge along this ray.
        edge = np.where(ray>0., high-radius, low+radius)
        axis = abs(ray)>1e-12
        maximum = min(MAX_START_DISTANCE,minimum+.14,float(np.min((edge-tee[:2])[axis]/ray[axis])))
        if maximum<minimum:
            continue
        for distance in (rng.uniform(minimum,maximum),minimum):
            start = tee[:2]+distance*ray
            lane = np.linspace(start,tee[:2],int(distance/.004)+2)
            if np.linalg.norm(lane-hole,axis=1).min()<radius+hole_radius+.007:
                continue
            if any(point_distances(lane,p).min()<radius+.007 for p in footprints):
                continue
            return {'start_m':[*start,tee[2]], 'velocity_m_s':[*(-ray*speed),0.],
                    'signed_route_angle_deg':float(side*angle_deg)}
    return None


class IncomingBall:
    def __init__(self, stage, layout):
        from pxr import Gf, UsdPhysics

        self.center = np.array([*layout['ball_xy'],layout['ball_radius']])
        self.start=np.asarray(layout['incoming_ball']['start_m'])
        self.velocity=np.asarray(layout['incoming_ball']['velocity_m_s'])
        prim = stage.GetPrimAtPath('/World/Sphere')
        self.kinematic = UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr()
        self.kinematic.Set(True)
        prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*self.start))
        self.ccd = prim.GetAttribute('physxRigidBody:enableCCD')
        self.ccd.Set(False)
        self.released = False
        self.release_time = None

    def release(self, now, shot_direction):
        from isaacsim.core.experimental.prims import RigidPrim

        if self.released:
            return
        angle = route_angle_deg(self.start-self.center,shot_direction)
        ball = RigidPrim('/World/Sphere')
        self.kinematic.Set(False)
        self.ccd.Set(True)
        spin = np.cross([0.,0.,1.], self.velocity)/self.center[2]
        ball.set_velocities(self.velocity,spin)
        self.released = True
        self.release_time = now
        print('[GolfV11] RELEASE',now,self.start.tolist(),self.velocity.tolist(),
              f'route_angle_deg={angle:.3f}',flush=True)
        return angle
