"""Metric ball tracking and a local velocity/acceleration fit for one incoming pass."""
from collections import deque

import cv2
import numpy as np

from golf_demo_gt_policy.scripts.v10.timing import MAX_FRAME_AGE, Measurement
from golf_demo_gt_policy.scripts.v10.tracking import CameraFeed
from golf_demo_gt_policy.scripts.v11.incoming_ball import MAX_START_DISTANCE


class IncomingTracker:
    def __init__(self):
        self.samples = deque()
        self.measurement = None
        self.direction = 0

    def update(self, measured):
        self.measurement = measured
        if measured is None:
            return
        self.samples.append(measured)
        while self.samples[0].stamp < measured.stamp-.23:
            self.samples.popleft()
        if len(self.samples)>1:
            delta=measured.world[1]-self.samples[0].world[1]
            self.direction=int(np.sign(delta)) if abs(delta)>.004 else 0

    def current(self, now):
        if self.measurement is None or not -.004<=now-self.measurement.stamp<=MAX_FRAME_AGE:
            return ()
        if len(self.samples)<4 or self.samples[-1].stamp-self.samples[0].stamp<.095:
            return ()
        return tuple(self.samples)

    def prediction(self, now, impact_delay, tee):
        samples=self.current(now)
        if not samples:
            return None
        t=np.array([m.stamp-now for m in samples])
        points=np.array([m.world[:2] for m in samples])
        position,velocity=np.linalg.lstsq(np.column_stack((np.ones(len(t)),t)),points,rcond=None)[0]
        speed=np.linalg.norm(velocity)
        if speed<.07:
            return None
        direction=velocity/speed
        delta=tee[:2]-position
        remaining=float(delta@direction)
        lateral=float(np.linalg.norm(delta-remaining*direction))
        # Estimate tangential deceleration from the same observations.
        # Shrink the curvature estimate toward zero over a short noisy baseline.
        x=np.column_stack((np.ones(len(t)),t,.5*t*t))
        regularizer=np.array([[0.,0.,.003]])
        fit=np.linalg.lstsq(np.vstack((x,regularizer)),np.r_[points@direction,0.],rcond=None)[0]
        decel=float(np.clip(-fit[2],0.,.55))
        corrected_speed=max(.07,float(fit[1])) if decel>.02 else float(speed)
        discriminant=corrected_speed**2-2*decel*remaining
        eta=2*remaining/(corrected_speed+np.sqrt(discriminant)) if discriminant>=0 else None
        return {'eta_s':eta,'lateral_m':lateral,'remaining_m':remaining,
                'xy_m':position.tolist(),'velocity_xy_m_s':velocity.tolist()}


class Tracking:
    gate = None
    gate_feed = None

    def __init__(self, stage, center, radius):
        self.center=np.asarray(center)
        self.radius=radius
        self.ball=IncomingTracker()
        self.last_images={}
        policy=stage.GetPrimAtPath('/World/GolfPolicy')
        length=policy.GetAttribute('golf:greenLength').Get()
        self.half_width=policy.GetAttribute('golf:greenWidth').Get()/2
        self.x_bounds=(max(0.,self.center[0]-MAX_START_DISTANCE),
                       min(length,self.center[0]+MAX_START_DISTANCE))
        aim=np.array([sum(self.x_bounds)/2,0.,self.center[2]])
        bounds=np.array([[x,y,z] for x in self.x_bounds for y in (-self.half_width,self.half_width)
                         for z in (0.,self.center[2]+.05)])
        self.ball_feed=CameraFeed(stage,'IncomingBall',aim+[.10,0.,1.65],aim,(896,720),bounds)

    def update(self, now, ball_active=True):
        frame=self.ball_feed.read(now)
        if frame is None:
            return
        stamp,color,world=frame
        measured=measure_ball(stamp, world, self.radius, self.x_bounds, self.half_width) if ball_active else None
        self.ball.update(measured)
        self.last_images['ball']=(stamp,color.copy(),measured)

    def close(self):
        self.ball_feed.close()


def measure_ball(stamp, world, radius, x_bounds, half_width):
    x,y,z=np.moveaxis(world,-1,0)
    mask=(x>x_bounds[0]-.03)&(x<x_bounds[1]+.03)
    mask&=(abs(y)<half_width)&(z>.007)&(z<2*radius+.004)
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    best=None
    for k,(u,v,w,h,count) in enumerate(stats[1:],1):
        if count<20 or min(w,h)<4:
            continue
        points=world[v:v+h,u:u+w][labels[v:v+h,u:u+w]==k]
        span=np.ptp(points,axis=0)
        if np.any(span[:2]>2.3*radius) or min(span[:2])<radius or span[2]<.009:
            continue
        points=points[::max(1,len(points)//400)].astype(float)
        xy=(points[:,:2].min(axis=0)+points[:,:2].max(axis=0))/2
        for _ in range(5):
            delta=xy-points[:,:2]
            distance=np.sqrt(np.sum(delta**2,axis=1)+(points[:,2]-radius)**2).clip(.001)
            xy-=np.linalg.lstsq(delta/distance[:,None],distance-radius,rcond=None)[0]
        residual=np.linalg.norm(points-np.r_[xy,radius],axis=1)-radius
        score=float(np.quantile(abs(residual),.8))
        if score<.0028 and (best is None or score<best[0]):
            best=(score,Measurement(stamp,float(xy[1]),tuple(map(int,(u,v,w,h))),
                                     (float(xy[0]),float(xy[1]),radius)))
    return best[1] if best else None
