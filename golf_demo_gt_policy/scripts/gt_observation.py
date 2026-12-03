"""GT target snapshot after each freshly generated court. No perception worker."""
from pathlib import Path
from datetime import datetime
import os,json
import numpy as np
from pxr import Gf,UsdGeom
from isaacsim.core.experimental.prims import RigidPrim
from golf_demo_gt_policy.scripts.gt_aim import resolve_aim


class GTObservation:
    def __init__(self,stage):
        self.stage=stage;self.root=Path(__file__).resolve().parents[1]
        self.phase='idle'

    def start(self,episode,sim_time):
        name=datetime.now().strftime('%Y%m%d-%H%M%S')+f'-pid{os.getpid()}-episode{episode:03d}'
        self.output=self.root/'observations/policy_runs'/name
        self.output.mkdir(parents=True)
        self.frames=0;self.start_time=sim_time;self.phase='warming'
        print('[GolfGT] SNAPSHOT_REQUESTED '+str(self.output),flush=True)

    def update(self,sim_time,playing):
        if self.phase!='warming' or not playing:return None
        self.frames+=1
        if self.frames<8 or sim_time-self.start_time<.1:return None
        stage=self.stage;cache=UsdGeom.XformCache()
        ball=np.asarray(RigidPrim('/World/Sphere').get_world_poses()[0].numpy())[0].astype(float)
        sphere=stage.GetPrimAtPath('/World/Sphere')
        scale=Gf.Transform(cache.GetLocalToWorldTransform(sphere)).GetScale()
        radius=float(sphere.GetAttribute('radius').Get()*scale[0])
        layout=json.loads(stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:courtLayout').Get())
        # The cup's actual world XY is the hole center. Its floor/mesh origin
        # may be below the green, so use the known flat rim plane Z=0.
        hole=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/GolfCup')).ExtractTranslation())
        hole[2]=0.
        entry=None;tangent=None;name=None
        if layout['components']:
            name=layout['components'][0]['name']
            prim=stage.GetPrimAtPath('/World/CourtComponents/'+name)
            matrix=cache.GetLocalToWorldTransform(prim)
            local=prim.GetAttribute('court:entryLocalXY').Get()
            local_tangent=prim.GetAttribute('court:entryTangentLocalXY').Get()
            entry=np.array(matrix.Transform(Gf.Vec3d(local[0],local[1],0.)))
            tangent=np.array(matrix.TransformDir(Gf.Vec3d(local_tangent[0],local_tangent[1],0.)))[:2]
            tangent=tangent/np.linalg.norm(tangent)
        aim=resolve_aim(ball,hole,entry,tangent,name)
        result={'source':'scene_gt','status':'OK','inputs':['GT rigid-body ball pose',
            'GT ball radius','GT hole center','GT first-component entry pose and flow tangent'],
            'targets':{'ball':{'position_world_m':ball.tolist(),'geometry':{'radius_m':radius}},
                'hole':{'position_world_m':hole.tolist()}},'aim':aim,
            'observation_directory':str(self.output),'sim_time_seconds':sim_time}
        (self.output/'gt_targets.json').write_text(json.dumps(result,indent=2)+'\n')
        self.phase='ready'
        print('[GolfGT] TARGETS '+json.dumps(result),flush=True)
        return result

    def cancel(self):self.phase='idle'
    def destroy(self):self.cancel()
