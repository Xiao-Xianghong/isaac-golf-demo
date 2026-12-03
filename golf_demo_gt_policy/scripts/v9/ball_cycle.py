"""Prescribed Y motion and a one-way handoff to PhysX contact dynamics."""
import math

import numpy as np

from .gate_timing import route_crossing, travel_time

PERIOD = 4.
AMPLITUDE = .30
DWELL = .5
BALL_PATH = '/World/Sphere'
# Handoff precedes predicted impact by several control ticks. The center
# window margin ensures the ball is already stopped when the handoff occurs.
HANDOFF_LEAD = .060
IMPACT_MARGIN = .100


def sample(time, offset):
    phase = (np.asarray(time)+offset) % PERIOD
    segment = np.minimum((phase / DWELL).astype(int), 7)
    start = np.array([0,0,1,1,0,0,-1,-1])[segment]*AMPLITUDE
    delta = np.array([0,1,0,-1,0,-1,0,1])[segment]*AMPLITUDE
    angle = math.pi*(phase/DWELL-segment)
    return start+delta*(1-np.cos(angle))/2, delta*math.pi/(2*DWELL)*np.sin(angle)


def choose_offset(stage, layout, timing):
    """Align one center dwell with a nominal gate passage near shot readiness."""
    for gate in layout.get('dynamic_gates', []):
        prim = stage.GetPrimAtPath('/World/CourtComponents/'+gate['id'])
        def parameter(key):
            return float(prim.GetAttribute('gate:'+key).Get())
        crossing = route_crossing(layout['route_xy'], gate, parameter('width_m'))
        if crossing is None:
            continue
        speed = stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:strokeSpeed').Get()
        try:
            travel = travel_time(crossing[0],speed*timing['ball_to_club_speed_ratio'],
                                 timing['equivalent_deceleration_m_s2'])
        except RuntimeError:
            continue
        midpoint = parameter('period_s')*(3+parameter('open_fraction')/2)-parameter('phase_offset_s')
        return (DWELL/2-(midpoint-travel)) % (PERIOD/2)
    return 0.


def preparation_delay(controller, start, offset):
    """Sample the planned preparation against the time-varying ball center."""
    times = np.linspace(0.,controller.strike_start,math.ceil(controller.strike_start/.01)+1)
    transforms = np.array([controller.kin.fk(controller.desired(t)[0])[1] for t in times])
    delays = np.arange(0.,PERIOD,.025)
    y, _ = sample(start+delays[:,None]+times,offset)
    positions = np.broadcast_to(controller.ball_start,(*y.shape,3)).copy()
    positions[:,:,1] += y
    local = np.einsum('bti,tij->btj',positions-transforms[None,:,:3,3],transforms[:,:3,:3])
    local -= [-.0032,.04355,.58035]
    half = np.array([.013,.057,.012])
    gap = np.linalg.norm(np.maximum(np.abs(local)-half,0.),axis=-1)-controller.radius
    valid = np.flatnonzero(gap.min(axis=1)>.008)
    if not len(valid):
        raise RuntimeError('No preparation start in the ball cycle clears the moving ball')
    return float(delays[valid[0]])


class MovingBall:
    def __init__(self, stage, center, offset):
        from pxr import Gf, UsdPhysics
        self.center = np.array(center)
        self.offset = offset
        self.released = False
        self.view = None
        prim = stage.GetPrimAtPath(BALL_PATH)
        self.ccd = prim.GetAttribute('physxRigidBody:enableCCD')
        self.ccd.Set(False)
        self.kinematic = UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        initial = self.center.copy()
        initial[1] += float(sample(0.,offset)[0])
        self.translation = prim.GetAttribute('xformOp:translate')
        self.translation.Set(Gf.Vec3d(*initial))
        self.rendered_y = initial[1]
        self.previous_time = None

    def update(self, now):
        if self.released or self.previous_time == now:
            return
        import warp as wp
        from pxr import Gf
        if self.view is None:
            from isaacsim.core.simulation_manager import SimulationManager
            simulation = SimulationManager.get_physics_simulation_view()
            if now<.05 or simulation is None or not simulation.is_valid:
                return
            self.view = simulation.create_rigid_body_view(BALL_PATH)
            device = self.view.get_transforms().device
            self.indices = wp.array([0],dtype=wp.int32,device=device)
        self.previous_time = now
        target = self.center.copy()
        target[1] += float(sample(now,self.offset)[0])
        # PhysX tensor kinematic targets do not write kinematic transforms
        # back to USD in the streaming app. Publish the same target to USD
        # while scripted motion owns the ball so the viewport follows it.
        if target[1] != self.rendered_y:
            self.translation.Set(Gf.Vec3d(*target))
            self.rendered_y = target[1]
        targets = wp.array([[*target,0.,0.,0.,1.]],dtype=wp.float32,device=self.indices.device)
        self.view.set_kinematic_targets(targets,self.indices)

    def position(self):
        return self.view.get_transforms().numpy()[0,:3].copy()

    def release(self, now):
        y, speed = sample(now,self.offset)
        if abs(y)>1e-6 or abs(speed)>1e-6:
            raise RuntimeError('Ball handoff would occur outside a stationary center dwell')
        actual = self.position()
        if np.linalg.norm(actual-self.center)>.002:
            raise RuntimeError('Physical ball has not reached the center before strike')
        self.kinematic.Set(False)
        self.ccd.Set(True)
        self.released = True
        return actual.tolist()
