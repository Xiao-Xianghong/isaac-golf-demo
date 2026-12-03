"""Reuse the resident overview worker while time and close-up tracking continue."""
from datetime import datetime
import json
import os

import numpy as np
from PIL import Image

from golf_demo_gt_policy.scripts.configure_observation_camera import CAMERA_PATH, WIDTH, HEIGHT, calibration
from golf_demo_gt_policy.scripts.v9.vision_course_observation import CourseObservation as V9Observation
from golf_demo_gt_policy.scripts.v10.tracking import Tracking

class CourseObservation(V9Observation):
    def __init__(self, stage):
        super().__init__(stage)
        self.version = stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:motionVersion').Get()
        self.tracking = None
        self.review = None

    def prepare_priors(self):
        from golf_demo_gt_policy.scripts.ball_parameters import settings as ball_settings

        dimensions = json.loads((self.root/f'config/court_dimensions_v{self.version}.json').read_text())
        radius = ball_settings()['diameter_m']/2
        self.geometry_priors = {
            'field_bounds_xy': [[0.,-dimensions['width_m']/2],[dimensions['length_m'],dimensions['width_m']/2]],
            'ball_radius_m': radius,
            'hole_radius_m': radius*dimensions['hole_diameter_ball_ratio'],
        }
        self.tee = [*dimensions['ball_xy_m'],radius]
        self.geometry_priors.update(strike_center_world_m=self.tee,
                                    strike_center_source='known_tee_fixture')
        if self.version == 10:
            self.geometry_priors['stationary_gate_course'] = True
        # These are shared asset/profile settings. Never provide the source
        # scene's initial offset or an actuator state to the observer.
        parameters = json.loads((self.root/f'config/court_components_v{self.version}.json').read_text())
        gate_settings = parameters['components'].get('lift_gate')
        self.gate_required = bool(gate_settings and gate_settings['enabled'])
        self.geometry_priors['scene_can_have_gate'] = self.gate_required
        self.gate_prior = None
        if gate_settings:
            gate = gate_settings['parameters']
            self.gate_prior = {k:gate[k] for k in ('period_s','open_fraction','closed_fraction','lift_m',
                'door_height_m','door_thickness_m','clear_height_m','closed_gap_m','width_m')}

    def start(self, episode, sim_time, _environment_ball):
        import omni.replicator.core as rep

        self.cancel()
        label = datetime.now().strftime('%Y%m%d-%H%M%S')
        self.output = self.root/f'observations/v{self.version}_runs'/f'{label}-pid{os.getpid()}-episode{episode:03d}'
        self.output.mkdir(parents=True)
        if self.product is None:
            self.product = rep.create.render_product(CAMERA_PATH,(WIDTH,HEIGHT),name='GolfV10Overview')
            self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            self.depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
            for annotator in (self.rgb,self.depth):
                annotator.attach([self.product])
        if self.version == 11:
            from golf_demo_gt_policy.scripts.v11.tracking import Tracking as IncomingTracking
            self.tracking = IncomingTracking(self.stage,self.tee,self.geometry_priors['ball_radius_m'])
        else:
            self.tracking = Tracking(self.stage)
        from golf_demo_gt_policy.scripts.v10.review import Review
        try:
            self.review = Review(self.output,self.product,self.rgb,self.version)
        except Exception as exc:
            print('[GolfV10Replay] Unable to start recording: '+str(exc),flush=True)
        self.phase = 'warming'
        self.start_time = sim_time
        print('[GolfV10] CAPTURE '+str(self.output),flush=True)

    def update(self, now, playing):
        self.worker.poll()
        if self.phase=='warming' and playing:
            if now-self.start_time < .25:
                return None
            rgb = np.asarray(self.rgb.get_data())
            depth = np.asarray(self.depth.get_data())
            if rgb.shape[:2] != (HEIGHT,WIDTH) or depth.size != WIDTH*HEIGHT:
                return None
            Image.fromarray(rgb[:,:,:3]).save(self.output/'rgb.png')
            np.save(self.output/'depth_m.npy',depth.reshape(HEIGHT,WIDTH))
            (self.output/'camera.json').write_text(json.dumps(calibration(self.stage),indent=2))
            if self.version == 11:
                self.geometry_priors['incoming_ball'] = True
            from pxr import UsdGeom

            mesh = UsdGeom.Mesh.Get(self.stage, '/World/golf_putter/Visuals/PutterMesh')
            points = np.asarray(mesh.GetPointsAttr().Get())
            world_to_tool = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()).GetInverse()
            # Both starting poses place the head beside the strike point.
            head = points[:,2] < -.53
            self.geometry_priors['putter_self_mask'] = {
                'world_to_local':np.array(world_to_tool).T.tolist(),
                'bounds':[[group.min(axis=0).tolist(),group.max(axis=0).tolist()]
                          for group in (points[head], points[~head])],
            }
            (self.output/'geometry_priors.json').write_text(json.dumps(self.geometry_priors,indent=2))
            self.request_id = self.worker.submit(self.output, observed_geometry=True)
            self.phase = 'inference'
            print('[GolfV10] INFERENCE (world continues)',flush=True)
        if self.phase=='inference':
            message = self.worker.message
            if message is None or message['type']=='started':
                return None
            if message['type']!='completed' or message['id']!=self.request_id:
                raise RuntimeError(f'V{self.version} observation failed; inspect '+str(self.output))
            result = json.loads((self.output/'perception.json').read_text())
            if result['status']!='OK':
                raise RuntimeError(f'V{self.version}: no observed route; inspect '+str(self.output/'route_overlay.png'))
            if self.gate_required and not any(obj['name']=='lift_gate' for obj in result['scene']['objects']):
                raise RuntimeError('V10: an enabled gate was not located in the overview observation')
            result['observation_directory'] = str(self.output)
            self.phase = 'ready'
            return result
        return None

    def cancel(self):
        super().cancel()
        self.finish_review()
        if self.tracking is not None:
            self.tracking.close()
            self.tracking = None

    def finish_review(self):
        if self.review is not None:
            review,self.review = self.review,None
            try:
                review.close()
            except Exception as exc:
                print('[GolfV10Replay] Unable to close recording: '+str(exc),flush=True)
