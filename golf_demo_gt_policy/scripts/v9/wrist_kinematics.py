"""V9: terminal-roll alignment in preparation; one J5/J6 driver during swing."""
import math
import numpy as np
from golf_demo_gt_policy.scripts.wrist_swing_kinematics import WristKinematics as BaseKinematics


def sample_segment(path,u,duration,profile='cubic'):
    if profile=='quintic':
        blend=u**3*(10-15*u+6*u*u)
        slope=30*u*u*(1-u)**2
    else:
        blend=u*u*(3-2*u)
        slope=6*u*(1-u)
    offset=blend*(len(path)-1)
    index=min(int(offset),len(path)-2)
    step=path[index+1]-path[index]
    return path[index]+(offset-index)*step,step*(len(path)-1)*slope/duration


def sample_trajectory(segments,time):
    for segment in segments:
        if time <= segment['end']:
            duration = segment['end']-segment['start']
            u = float(np.clip((time-segment['start'])/duration,0,1))
            path = np.asarray(segment['q_path'])
            q,dq=sample_segment(path,u,duration,segment.get('profile','cubic'))
            return q,dq,segment['label']
    return np.asarray(segments[-1]['q_path'][-1]),np.zeros(7),'observe'


class WristKinematics(BaseKinematics):
    def solve(self,prehit,direction,warm,joint=6,all_candidates=False,seed_count=16):
        from scipy.optimize import least_squares
        driver=joint-1;side=np.cross([0.,0.,1.],direction)
        low=self.limits[:6,0].copy();high=self.limits[:6,1].copy()
        low[driver]+=math.pi/4;high[driver]-=math.pi/4
        rng=np.random.default_rng(41);candidates=[];diagnostics=dict(residual=0,roll=0,face=0,links=0,floor=0)
        # Shaft/TPC and driver axes do not depend on terminal roll. Solve
        # the arm once, then align the face using that free preparation roll.
        for q7 in [0.]:
            for axis_sign in [1.,-1.]:
                target_axis=axis_sign*side
                def residual(x):
                    p,t,origins,axes,links=self.fk(np.r_[x,q7],True)
                    velocity=np.cross(axes[driver],p-origins[driver])
                    return np.r_[4*(p-prehit),axes[driver]-target_axis,velocity[2]]
                seeds=[np.clip(warm[:6],low+1e-5,high-1e-5)]+[rng.uniform(low,high) for _ in range(seed_count)]
                for seed in seeds:
                    res=least_squares(residual,seed,bounds=(low,high),max_nfev=180,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                    if np.linalg.norm(res.fun)>.0005:
                        diagnostics["residual"]+=1;continue
                    q=np.r_[res.x,0.]
                    face0=self.fk(q)[1][:3,0];q[6]=math.pi/2
                    face90=self.fk(q)[1][:3,0]
                    roll=math.atan2(float(face90@direction),float(face0@direction))
                    choices=[float(np.clip(roll+2*math.pi*i,self.limits[6,0]+1e-6,self.limits[6,1]-1e-6)) for i in (-1,0,1)]
                    # At a terminal-roll limit use the closest physical face
                    # orientation, then enforce the unchanged face constraints.
                    def alignment(value):
                        trial=q.copy();trial[6]=value
                        return float(self.fk(trial)[1][:3,0]@direction)
                    q[6]=max(choices,key=alignment)
                    p,t,origins,axes,links=self.fk(q,True)
                    # Verify the analytic roll really preserves the solved TPC.
                    if np.linalg.norm(p-prehit)>.0002:continue
                    face=t[:3,0]
                    if face@direction<.97 or abs(face[2])>.23:
                        diagnostics["face"]+=1;continue
                    if min(v[2] for v in links[2:])<.08:
                        diagnostics["links"]+=1;continue
                    axis=axes[driver];pivot=origins[driver];velocity=np.cross(axis,p-pivot)
                    sign=1. if velocity@direction>0 else -1.
                    back=q.copy();back[driver]-=sign*math.pi/4
                    follow=q.copy();follow[driver]+=sign*math.pi/4
                    clearance=1.
                    for theta in np.linspace(-math.pi/4,math.pi/4,73):
                        test=q.copy();test[driver]+=sign*theta
                        clearance=min(clearance,self.head_clearance(test))
                    if clearance<.001:
                        diagnostics["floor"]+=1;continue
                    if any(np.linalg.norm(q-item[1]["q"])<1e-3 for item in candidates):continue
                    score=float(np.linalg.norm(q-warm))+(2. if face[2]<0 else 0.)
                    candidates.append((score,dict(q=q,back=back,follow=follow,axis=axis,pivot=pivot,
                        radius=float(np.linalg.norm(velocity)),sign=sign,prehit=p,driver=driver,
                        min_floor_clearance_m=clearance,face_loft_deg=float(math.degrees(math.asin(face[2]))))))
                    if len(candidates)>=6:break
        print('WRIST_POSE_DIAGNOSTICS J'+str(joint)+' '+str(diagnostics),flush=True)
        if not candidates:raise RuntimeError(f'No J{joint}-only pose supports this direction, full90deg swing and ground clearance.')
        ordered=[item[1] for item in sorted(candidates,key=lambda item:item[0])]
        return ordered if all_candidates else ordered[0]
