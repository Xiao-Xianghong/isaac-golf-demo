"""One-shot trajectory dispatch for a stationary ball and an observed moving door."""
import json
from pathlib import Path

import numpy as np

from golf_demo_gt_policy.scripts.v9.gate_timing import route_crossing
from golf_demo_gt_policy.scripts.v9.vision_swing_controller import VisionSwingController as V9Controller
from golf_demo_gt_policy.scripts.v9.wrist_swing_controller import WristSwingController
from golf_demo_gt_policy.scripts.v10.timing import gate_window_wait_reason, passage_bounds
from golf_demo_gt_policy.scripts.v10.tracking import gate_geometry


class VisionSwingController(WristSwingController):
    planning_scene = V9Controller.planning_scene

    def __init__(self, stage, observation, tracking, gate_prior, handoff):
        super().__init__(stage,observation)
        self.mode = 'wrist_swing_v10_online_timing'
        self.tracking, self.gate_prior, self.handoff = tracking,gate_prior,handoff
        self.settings = {'max_hold_s':44.} if gate_prior is None else json.loads((Path(__file__).resolve().parents[2]/'config/gate_timing_v9.json').read_text())
        self.prepare_started = self.strike_command = None
        self.decision = {'stage':'Planning swing','allowed':False,'reason':'Waiting for IK'}
        self.timing_status = self.decision['reason']
        self.wait_started = None
        self.crossing = self.passage = None
        geometry = gate_geometry(observation) if gate_prior is not None else None
        if geometry is not None:
            tracking.set_gate(geometry,gate_prior)
            xy,axis = geometry
            path = [observation['targets']['ball']['position_world_m'][:2]]
            for component in observation['route']['components']:
                path.extend(component['path_xy_m'])
            path.append(observation['targets']['hole']['position_world_m'][:2])
            self.crossing = route_crossing(path,{'translation_xy_m':xy,'entry_direction_xy':axis},
                                           gate_prior['width_m'])
            if any(port['name']=='lift_gate' for port in observation['route']['components']) and self.crossing is None:
                raise RuntimeError('V10 visual route does not cross the measured gate opening')
        self.log_path = self.output/'online_timing.jsonl'

    def plan(self):
        super().plan()
        if self.planned:
            self.impact = self.swing['impact_time_s']-self.strike_start
            if self.crossing:
                speed = self.planned_impact_speed*self.settings['ball_to_club_speed_ratio']
                self.passage = passage_bounds(*self.crossing,self.radius,self.gate_prior,self.impact,speed,self.settings)
                if min(self.gate_prior['clear_height_m'],self.gate_prior['closed_gap_m']+self.gate_prior['lift_m']) < 2*self.radius+self.settings['clearance_margin_m']:
                    raise RuntimeError('V10 gate travel cannot clear the ball')
            self.wait_started = self.now
            self.elapsed = 0.

    def set_decision(self, stage, allowed, reason):
        decision = {'stage':stage,'allowed':bool(allowed),'reason':reason}
        if self.decision != decision:
            self.decision = decision
            self.record('decision',**decision)
        self.timing_status = reason

    def record(self, event, **values):
        data = {'event':event,'sim_s':self.now,**values}
        for name in ('ball',) if self.gate_prior is None else ('ball','gate'):
            tracker = getattr(self.tracking,name,None)
            measurement = tracker.measurement if tracker is not None else None
            if measurement is not None:
                phase = tracker.current(self.now)
                data[name] = {'frame_s':measurement.stamp,'position_m':measurement.value,
                              'direction':tracker.direction,'candidate_count':len(phase)}
        with self.log_path.open('a') as stream:
            stream.write(json.dumps(data)+'\n')
        if event!='decision':
            print('[GolfV10] '+json.dumps(data),flush=True)

    def update(self, dt):
        if dt <= 0 or self.failed or self.result is not None:
            return
        import omni.timeline

        self.now = omni.timeline.get_timeline_interface().get_current_time()
        if not self.planned:
            super().update(dt)
            return
        if self.prepare_started is None:
            self.prepare_started = self.now
            self.set_decision('Prepare',True,'Preparing with the ball at the fixed strike point')
            self.record('prepare_command')
        super().update(dt)
        if self.phase in ('prepare','descent','prehit_hold','backswing') and self.now>self.prepare_started:
            self.set_decision('Preparing',False,'Executing the prepared trajectory')
        if self.phase=='strike' and self.strike_command is not None and self.now>self.strike_command:
            self.set_decision('Swing',False,'Executing the committed swing')
        if self.phase=='observe':
            self.set_decision('Observe',False,'Swing completed')

    def wait_for_release(self):
        if self.strike_command is not None:
            return False
        if self.phase=='back_hold' and self.decision['stage']!='Forward swing':
            self.wait_started = self.now
        if self.now-self.wait_started > self.settings['max_hold_s']:
            raise RuntimeError('V10 timed out waiting for a visually confirmed strike window')
        back = np.asarray(self.swing['segments'][-1]['q_path'][0])
        if np.max(np.abs(self.current_q()-back))>.025:
            self.set_decision('Forward swing',False,'Waiting for wrist to settle')
            return True
        reason = self.gate_wait_reason(self.now)
        allowed = reason is None
        self.set_decision('Forward swing',allowed,reason or 'Ready to swing')
        if not allowed:
            return True
        self.strike_command = self.now
        fields = {'impact_delay_s':self.impact}
        if self.passage is not None:
            fields['gate_pass_after_command_s'] = self.passage
        self.record('strike_command',**fields)
        return False

    def gate_wait_reason(self, now):
        tracker = self.tracking.gate
        phase = tracker.current(now) if tracker else np.empty(0)
        return gate_window_wait_reason(phase,self.passage,self.gate_prior,self.settings,self.radius)
