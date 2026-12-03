"""V9 wrist execution from observation-only targets and collision scene."""
from pathlib import Path
import json

import numpy as np

from .ball_cycle import DWELL, HANDOFF_LEAD, IMPACT_MARGIN, PERIOD, preparation_delay

from golf_demo_gt_policy.scripts.v9.gate_timing import GatePass, route_crossing, schedule, travel_time
from golf_demo_gt_policy.scripts.v9.wrist_swing_controller import WristSwingController

class VisionSwingController(WristSwingController):
    def __init__(self,stage,observation,layout,moving_ball):
        assert observation['source']=='rgbd_coarse_ports'
        assert observation['route']['status']=='OK'
        super().__init__(stage,observation)
        self.mode='wrist_swing_v9_vision'
        self.moving_ball = moving_ball
        self.gates = []
        self.released = False
        self.release_plan = self.hold_started = None
        self.timing_status = ''
        self.configure_gate_timing(layout)

    def planning_scene(self):
        # No stage lookup, no environment roles/counts/ports, no selected GT route.
        scene=self.observation['scene']
        keys = ('id', 'name', 'translation_xy_m', 'yaw_rad', 'observed_box_m',
                'observed_collision_xy_m', 'component_type', 'geometry_pose_xy_m',
                'geometry_pose_yaw_rad', 'observed_voxels_m')
        placed = [{key: obj[key] for key in keys if key in obj} for obj in scene['objects']]
        return {'components':placed,'obstacles':[],'distractors':[]},scene['geometry_priors']

    def configure_gate_timing(self, layout):
        config_path = Path(__file__).resolve().parents[2]/'config/gate_timing_v9.json'
        self.timing_config = json.loads(config_path.read_text())
        # Privileged door locations and schedule are deliberately confined to
        # this layer. The v7 vision result still decides the strike direction.
        path = [self.observation['targets']['ball']['position_world_m'][:2]]
        for port in self.observation['route']['components']:
            path.extend(port['path_xy_m'])
        path.append(self.observation['targets']['hole']['position_world_m'][:2])
        for gate in layout.get('dynamic_gates', []):
            prim_path = '/World/CourtComponents/'+gate['id']
            prim = self.stage.GetPrimAtPath(prim_path)
            keys = ('width_m','door_thickness_m','door_height_m','closed_gap_m','lift_m',
                    'phase_offset_s','period_s','open_fraction','clear_height_m')
            params = {key:float(prim.GetAttribute('gate:'+key).Get()) for key in keys}
            crossing = route_crossing(path, gate, params['width_m'])
            if crossing is None:
                continue
            # Prefer the known ball-center path length to this same door.
            truth = route_crossing(layout['route_xy'], gate, params['width_m'])
            distance, inclination = truth if truth else crossing
            self.gates.append((gate, params, distance, inclination))

    def plan(self):
        super().plan()
        if self.planned:
            import omni.timeline
            timeline = omni.timeline.get_timeline_interface()
            now = timeline.get_current_time()
            self.preparation_delay_s = preparation_delay(self,now,self.moving_ball.offset)
            self.elapsed = -self.preparation_delay_s
            timeline.set_end_time(max(timeline.get_end_time(),now+self.preparation_delay_s+
                self.strike_end+13+self.timing_config['max_hold_s']))

    def wait_for_release(self):
        if self.released:
            return False
        import omni.timeline
        now = omni.timeline.get_timeline_interface().get_current_time()
        if self.hold_started is None:
            self.hold_started = now
        deadline = self.hold_started+self.timing_config['max_hold_s']
        if now >= deadline:
            raise RuntimeError('V9 timed out holding at the end of the backswing')
        back = np.asarray(self.swing['segments'][-1]['q_path'][0])
        if np.max(np.abs(self.current_q()-back))>.025:
            self.timing_status = 'Waiting for wrist to settle'
            return True
        config = self.timing_config
        if self.release_plan is None or now > self.release_plan['latest_release_s']:
            impact_delay = self.swing['impact_time_s']-self.strike_start
            launch_speed = self.planned_impact_speed*config['ball_to_club_speed_ratio']
            uncertainty = config['travel_uncertainty_fraction']
            passes = [GatePass('center_dwell', PERIOD/2, self.moving_ball.offset, DWELL,
                               impact_delay, impact_delay, IMPACT_MARGIN, 'ball')]
            distances = []
            for gate, params, distance, inclination in self.gates:
                clearance = 2*self.radius+config['clearance_margin_m']
                if min(params['closed_gap_m']+params['lift_m'],params['clear_height_m']) < clearance:
                    raise RuntimeError('Gate full-open clearance is below the ball diameter plus margin')
                half = (self.radius+params['door_thickness_m']/2)/max(.1,inclination)
                arrival = travel_time(max(0.,distance-half),launch_speed,config['equivalent_deceleration_m_s2'])
                departure = travel_time(distance+half,launch_speed,config['equivalent_deceleration_m_s2'])
                passes.append(GatePass(gate['id'],params['period_s'],params['phase_offset_s'],
                    params['period_s']*params['open_fraction'],impact_delay+arrival*(1-uncertainty),
                    impact_delay+departure*(1+uncertainty),config['window_margin_s']))
                distances.append({'gate':gate['id'], 'distance_m':distance,
                                  'ball_entry_after_impact_s':arrival, 'ball_exit_after_impact_s':departure})
            self.release_plan = schedule(now, deadline, passes)
            self.release_plan.update({'status':'waiting','hold_start_s':self.hold_started,
                'impact_delay_s':impact_delay,'ball_phase_offset_s':self.moving_ball.offset,
                'preparation_delay_s':self.preparation_delay_s,'estimated_launch_speed_m_s':launch_speed,
                'distances':distances,'pass_bounds':[vars(p) for p in passes]})
            self.write_timing()
        wait = self.release_plan['release_s']-now
        self.timing_status = f'Ball / gate shot in {max(0.,wait):.2f} sim s'
        if wait > 0:
            return True
        self.release_plan.update(status='released',release_command_sim_s=now,
                                 predicted_impact_sim_s=now+self.release_plan['impact_delay_s'])
        self.released = True
        self.timing_status = 'Ball / gate shot released'
        self.write_timing()
        print('[GolfV9] GATE_RELEASE '+json.dumps(self.release_plan),flush=True)
        return False

    def before_command(self, phase):
        if phase != 'strike' or self.moving_ball.released:
            return
        import omni.timeline
        now = omni.timeline.get_timeline_interface().get_current_time()
        if now >= self.release_plan['predicted_impact_sim_s']-HANDOFF_LEAD:
            position = self.moving_ball.release(now)
            self.release_plan.update(ball_handoff_sim_s=now,ball_handoff_position_world_m=position)
            self.write_timing()

    def write_timing(self):
        (self.output/'gate_timing.json').write_text(json.dumps(self.release_plan,indent=2)+'\n')
