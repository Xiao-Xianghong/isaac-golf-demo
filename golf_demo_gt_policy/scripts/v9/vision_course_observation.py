"""Fresh fixed-camera capture, paused physics during nonblocking online inference."""
from pathlib import Path
from datetime import datetime
import json,os,time
import numpy as np
from PIL import Image
from golf_demo_gt_policy.scripts.configure_observation_camera import calibration
from golf_demo_gt_policy.scripts.v9.vision_worker_client import VisionWorkerClient

class CourseObservation:
    def __init__(self,stage):
        self.stage=stage;self.root=Path(__file__).resolve().parents[2]
        self.runtime=json.loads((self.root/'config/perception_runtime_v9.json').read_text())
        self.worker=VisionWorkerClient(self.root,self.runtime)
        self.product=None;self.rgb=None;self.depth=None
        self.request_id=None;self.phase='idle'

    def prepare_priors(self):
        from golf_demo_gt_policy.scripts.v9 import compact_court
        dims=compact_court.settings(self.stage)
        from golf_demo_gt_policy.scripts.ball_parameters import settings as ball_settings
        radius=ball_settings()['diameter_m']/2
        priors={'field_bounds_xy':[[0,-dims['width_m']/2],[dims['length_m'],dims['width_m']/2]],
            'ball_radius_m':radius,'hole_radius_m':radius*dims['hole_diameter_ball_ratio']}
        from golf_demo_gt_policy.scripts.v9.bounded_geometry import dimensions
        priors['components']=dimensions(self.root)
        # Geometry only: the policy is not given the environment's gate clock,
        # phase, hold fractions or actuator settings.
        self.geometry_priors=priors

    def start(self,episode,sim_time,moving_ball):
        self.cancel();name=datetime.now().strftime('%Y%m%d-%H%M%S')+f'-pid{os.getpid()}-episode{episode:03d}'
        self.output=self.root/'observations/v9_runs'/name;self.output.mkdir(parents=True)
        if self.product is None:
            import omni.replicator.core as rep
            from golf_demo_gt_policy.scripts.configure_observation_camera import CAMERA_PATH,WIDTH,HEIGHT
            self.product=rep.create.render_product(CAMERA_PATH,(WIDTH,HEIGHT),name='GolfPolicyObservation')
            self.rgb=rep.AnnotatorRegistry.get_annotator('rgb');self.depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
            self.rgb.attach([self.product]);self.depth.attach([self.product])
        self.moving_ball=moving_ball
        self.geometry_priors['strike_center_world_m']=moving_ball.center.tolist()
        self.frames=0;self.start_time=sim_time;self.phase='warming'
        print('[GolfVisionV9] CAPTURE '+str(self.output),flush=True)

    def update(self,sim_time,playing):
        import omni.timeline
        self.worker.poll()
        if self.phase=='warming':
            if not playing:return None
            self.frames+=1
            if self.frames<30 or sim_time-self.start_time<.3:return None
            # Observe inside the stationary center dwell so the RGB-D frame
            # and the ball's mask refer to the fixed tee.
            center_phase=(sim_time+self.moving_ball.offset)%2.
            if not .12<=center_phase<=.42:return None
            rgb=np.asarray(self.rgb.get_data());depth=np.asarray(self.depth.get_data())
            if rgb.size==0 or depth.size==0:return None
            rgb=rgb[...,:3].copy();depth=depth.reshape(1080,1920).copy()
            Image.fromarray(rgb).save(self.output/'rgb.png');np.save(self.output/'depth_m.npy',depth)
            (self.output/'camera.json').write_text(json.dumps(calibration(self.stage),indent=2))
            (self.output/'geometry_priors.json').write_text(json.dumps(self.geometry_priors,indent=2))
            self.request_id=self.worker.submit(self.output)
            self.phase='inference';self.inference_started=time.monotonic();omni.timeline.get_timeline_interface().pause()
            print('[GolfVisionV9] INFERENCE (physics paused, UI remains live)',flush=True)
        if self.phase=='inference':
            message=self.worker.message
            if message is None or message['type']=='started':return None
            if message['type']!='completed':
                self.phase='failed';raise RuntimeError('V9 observation failed; see '+str(self.output/'perception_failure.json'))
            assert message['id']==self.request_id
            result=json.loads((self.output/'perception.json').read_text())
            if result['status']!='OK':
                self.phase='failed';raise RuntimeError('V9: no observed route; inspect '+str(self.output/'route_overlay.png'))
            result['observation_directory']=str(self.output);self.phase='ready'
            omni.timeline.get_timeline_interface().play()
            print('[GolfVisionV9] READY route='+','.join(o['object_id'] for o in result['route']['components']),flush=True)
            return result
        return None

    def cancel(self):
        self.worker.cancel();self.request_id=None
        self.phase='idle'

    def destroy(self):
        import omni.usd
        self.cancel();self.worker.close()
        if self.product is not None:
            self.rgb.detach([self.product]);self.depth.detach([self.product])
            if omni.usd.get_context().get_stage()==self.stage:self.product.destroy()
            self.product=None
