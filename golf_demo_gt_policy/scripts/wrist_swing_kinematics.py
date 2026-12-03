"""URDF FK and constrained near-wrist swing preparation; pure CPU, no simulator."""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import numpy as np
def axis_rotation(axis,angle):
    x,y,z=axis;k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+math.sin(angle)*k+(1-math.cos(angle))*(k@k)


def rpy_rotation(rpy):
    roll,pitch,yaw=rpy
    return axis_rotation([0.,0.,1.],yaw)@axis_rotation([0.,1.,0.],pitch)@axis_rotation([1.,0.,0.],roll)


URDF = Path(__file__).resolve().parents[1] / 'assets/flexiv_rizon4/kinematics/flexiv_rizon4.urdf'

class WristKinematics:
    def __init__(self,base_position,base_rotation,length):
        self.base=np.eye(4);self.base[:3,3]=base_position;self.base[:3,:3]=base_rotation;self.length=length
        self.joints=[];limits=[]
        for joint in ET.parse(URDF).getroot().findall('joint'):
            origin=joint.find('origin');t=np.eye(4)
            if origin is not None:
                t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                t[:3,:3]=rpy_rotation(np.fromstring(origin.get('rpy','0 0 0'),sep=' '))
            axis=joint.find('axis');axis=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else None
            self.joints.append((t,axis))
            lim=joint.find('limit')
            if lim is not None:limits.append([float(lim.get(k)) for k in ['lower','upper','velocity']])
        self.limits=np.array(limits)

    def fk(self,q,frames=False):
        t=self.base.copy();i=0;origins=[];axes=[];links=[]
        for origin,axis in self.joints:
            t=t@origin
            if axis is not None:
                origins.append(t[:3,3].copy());axes.append(t[:3,:3]@axis)
                r=np.eye(4);r[:3,:3]=axis_rotation(axis,q[i]);t=t@r;i+=1
            links.append(t[:3,3].copy())
        point=t[:3,3]+t[:3,:3]@np.array([0,0,self.length])
        return (point,t,origins,axes,links) if frames else (point,t)

    def head_clearance(self,q):
        _,t=self.fk(q)
        corners=[np.array([-.0032+x,.04355+y,.58035+z]) for x in [-.013,.013] for y in [-.057,.057] for z in [-.012,.012]]
        return min(float((t[:3,:3]@v+t[:3,3])[2]) for v in corners)

    def solve(self,prehit,direction,warm,joint=6,all_candidates=False):
        from scipy.optimize import least_squares
        driver=joint-1;side=np.cross([0.,0.,1.],direction)
        low=self.limits[:6,0].copy();high=self.limits[:6,1].copy()
        low[driver]+=math.pi/4;high[driver]-=math.pi/4
        rng=np.random.default_rng(41);candidates=[]
        for q7 in ([0.] if joint==6 else [math.pi/2,-math.pi/2]):
            for axis_sign in [1.,-1.]:
                target_axis=axis_sign*side
                def residual(x):
                    p,t,origins,axes,links=self.fk(np.r_[x,q7],True)
                    velocity=np.cross(axes[driver],p-origins[driver])
                    return np.r_[4*(p-prehit),axes[driver]-target_axis,velocity[2]]
                seeds=[np.clip(warm[:6],low+1e-5,high-1e-5)]+[rng.uniform(low,high) for _ in range(16)]
                for seed in seeds:
                    res=least_squares(residual,seed,bounds=(low,high),max_nfev=180,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                    if np.linalg.norm(res.fun)>.0005:continue
                    q=np.r_[res.x,q7];p,t,origins,axes,links=self.fk(q,True)
                    face=t[:3,0]
                    if face@direction<.97 or abs(face[2])>.23:continue
                    if min(v[2] for v in links[2:])<.08:continue
                    axis=axes[driver];pivot=origins[driver];velocity=np.cross(axis,p-pivot)
                    sign=1. if velocity@direction>0 else -1.
                    back=q.copy();back[driver]-=sign*math.pi/4
                    follow=q.copy();follow[driver]+=sign*math.pi/4
                    clearance=1.
                    for theta in np.linspace(-math.pi/4,math.pi/4,73):
                        test=q.copy();test[driver]+=sign*theta
                        clearance=min(clearance,self.head_clearance(test))
                    if clearance<.001:continue
                    if any(np.linalg.norm(q-item[1]["q"])<1e-3 for item in candidates):continue
                    score=float(np.linalg.norm(q-warm))+(2. if face[2]<0 else 0.)
                    candidates.append((score,dict(q=q,back=back,follow=follow,axis=axis,pivot=pivot,
                        radius=float(np.linalg.norm(velocity)),sign=sign,prehit=p,driver=driver,
                        min_floor_clearance_m=clearance,face_loft_deg=float(math.degrees(math.asin(face[2]))))))
                    if len(candidates)>=6:break
        if not candidates:raise RuntimeError(f'No J{joint}-only pose supports this direction, full90deg swing and ground clearance.')
        ordered=[item[1] for item in sorted(candidates,key=lambda item:item[0])]
        return ordered if all_candidates else ordered[0]
