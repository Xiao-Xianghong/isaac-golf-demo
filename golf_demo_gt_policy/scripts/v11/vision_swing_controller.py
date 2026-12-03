"""Prepare first, then intercept a single physically rolling ball."""
import numpy as np

from golf_demo_gt_policy.scripts.v9.wrist_swing_controller import WristSwingController
from golf_demo_gt_policy.scripts.v10.vision_swing_controller import VisionSwingController
from golf_demo_gt_policy.scripts.v11.incoming_ball import route_angle_deg


class IncomingSwingController(VisionSwingController):
    def __init__(self, stage, observation, tracking, release_ball):
        super().__init__(stage,observation,tracking,None,release_ball)
        self.mode = 'wrist_swing_v11_incoming_ball'
        self.ball_release_s = None

    def plan(self):
        WristSwingController.plan(self)
        if self.planned:
            self.impact = self.swing['impact_time_s']-self.strike_start
            self.elapsed = 0.

    def update(self, dt):
        if dt<=0 or self.failed or self.result is not None:
            return
        import omni.timeline

        self.now = omni.timeline.get_timeline_interface().get_current_time()
        if not self.planned:
            WristSwingController.update(self,dt)
            return
        if self.prepare_started is None:
            self.prepare_started = self.now
            self.set_decision('Prepare',True,'Preparing before ball release')
            self.record('prepare_command')
        WristSwingController.update(self,dt)
        if self.phase in ('prepare','descent','prehit_hold','backswing') and self.now>self.prepare_started:
            self.set_decision('Preparing',False,'Executing the prepared trajectory')
        elif self.phase=='strike' and self.now>self.strike_command:
            self.set_decision('Swing',False,'Executing the committed swing')
        elif self.phase=='observe':
            self.set_decision('Observe',False,'Swing completed')

    def wait_for_release(self):
        if self.strike_command is not None:
            return False
        back = np.asarray(self.swing['segments'][-1]['q_path'][0])
        velocities = self.robot.get_dof_velocities().numpy()[0,self.joint_indices]
        if self.ball_release_s is None:
            if np.max(np.abs(self.current_q()-back))>.025 or np.max(np.abs(velocities))>.10:
                self.set_decision('Forward swing',False,'Waiting for wrist to settle')
                return True
            angle = self.handoff(self.direction)
            self.ball_release_s = self.now
            self.record('ball_release',route_angle_deg=angle)
            self.set_decision('Forward swing',False,'Tracking the incoming ball')
            return True
        prediction = self.tracking.ball.prediction(self.now,self.impact,self.ball_start)
        if self.now-self.ball_release_s>7. or (prediction and prediction['remaining_m']<-.018):
            self.record('strike_window_missed')
            raise RuntimeError('The single incoming ball window expired without a confirmed strike.')
        if prediction and prediction['eta_s'] is not None and prediction['lateral_m']<.010:
            angle = route_angle_deg(prediction['velocity_xy_m_s'],self.direction)
            prediction['route_angle_deg'] = angle
            # Command at the control tick nearest the predicted trigger.
            error = prediction['eta_s']-self.impact
            if -.024<=error<=.012:
                self.set_decision('Forward swing',True,'Ready to intercept the incoming ball')
                self.strike_command=self.now
                self.record('strike_command',impact_delay_s=self.impact,incoming_prediction=prediction)
                return False
        self.set_decision('Forward swing',False,'Tracking the incoming ball')
        return True

    def before_command(self, phase):
        # The ball is already a free rigid body when the wrist begins the swing.
        pass
