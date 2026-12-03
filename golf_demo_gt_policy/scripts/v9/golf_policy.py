"""V9 observation-only coarse-to-fine first-entry policy. TPC = EE + R_EE @ [0, 0, length].

The CAD tool is mounted with Ry(pi), so flange +Z is the straight shaft
direction. The pre-shot ball follows a prescribed kinematic target, then PhysX owns it.
"""
from pathlib import Path
import sys
import json
import math

import numpy as np
from pxr import Gf, UsdGeom
from omni.behavior.scripting.core import BehaviorScript
from isaacsim.core.experimental.prims import Articulation
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver


ROBOT_PATH = "/World/flexiv_rizon4"
POLICY_PATH = "/World/GolfPolicy"
RIZON_CONFIG = Path(__file__).resolve().parents[2] / 'assets/flexiv_rizon4/kinematics'


def array(value, width):
    if hasattr(value, 'numpy'):
        value = value.numpy()
    return np.asarray(value, dtype=float).reshape(-1, width)[0]


def world_pose(stage, path):
    m = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    q = Gf.Transform(m).GetRotation().GetQuat()
    return np.array(m.ExtractTranslation()), np.r_[q.GetReal(), q.GetImaginary()]


def rotation(q):
    return np.array(Gf.Matrix3d(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))).T


def quaternion(r):
    q = Gf.Matrix3d(*map(float, r.T.reshape(-1))).ExtractRotation().GetQuat()
    return np.r_[q.GetReal(), q.GetImaginary()]


def slerp(a, b, t):
    qa = Gf.Quatd(float(a[0]), Gf.Vec3d(*map(float, a[1:])))
    qb = Gf.Quatd(float(b[0]), Gf.Vec3d(*map(float, b[1:])))
    q = Gf.Slerp(float(t), qa, qb)
    return np.r_[q.GetReal(), q.GetImaginary()]


class PuttingController:
    def __init__(self, stage, observation):
        self.stage = stage
        self.observation = observation
        self.output = Path(observation['observation_directory'])
        config = stage.GetPrimAtPath(POLICY_PATH)
        self.length = float(config.GetAttribute('golf:clubLength').Get())
        self.clearance = float(config.GetAttribute('golf:prehitClearance').Get())
        self.stroke_speed = float(config.GetAttribute('golf:strokeSpeed').Get())
        self.manual_controls=json.loads(config.GetAttribute('golf:manualControls').Get())
        self.robot = Articulation(ROBOT_PATH)
        self.solver = LulaKinematicsSolver(
            robot_description_path=str(RIZON_CONFIG / 'rmpflow/flexiv_rizon4_robot_description.yaml'),
            urdf_path=str(RIZON_CONFIG / 'flexiv_rizon4.urdf'))
        # Robot-base calibration is known; targets come from the observation.
        self.solver.set_robot_base_pose(*world_pose(stage, ROBOT_PATH))
        self.joint_names = self.solver.get_joint_names()
        self.joint_indices = [self.robot.dof_names.index(name) for name in self.joint_names]
        import xml.etree.ElementTree as ET
        urdf=ET.parse(str(RIZON_CONFIG/'flexiv_rizon4.urdf')).getroot()
        urdf_limits={j.attrib['name']:float(j.find('limit').attrib['velocity'])
            for j in urdf.findall('joint') if j.find('limit') is not None}
        physical=np.asarray(self.robot.get_dof_max_velocities().numpy())[0,self.joint_indices]
        self.joint_speed_limits=np.minimum(physical,[urdf_limits[n] for n in self.joint_names])
        if np.any(self.joint_speed_limits<=0):raise RuntimeError('Robot has a nonpositive joint velocity limit')
        self.velocity_fraction=float(self.manual_controls['joint_velocity_fraction'])
        self.time_scales={}
        self.strike_samples=[];self.max_strike_tracking_error=0.;self.max_actual_tpc_speed=0.
        self.max_actual_joint_speed_ratio=0.;self._previous_tpc=None
        self._previous_target_tpc=None;self.max_strike_command_tracking_error=0.;self.max_strike_line_deviation=0.

        self.solver.max_num_descents = 1
        self.elapsed = 0.0
        self.phase = 'settle'
        self.planned = False
        self.failed = False
        self.result = None
        self.max_ik_position_error = 0.0
        self.max_ik_angle_error = 0.0
        self.max_joint_step = 0.0
        self.prehit_error = None
        self.samples = []

    def current_q(self):
        return np.asarray(self.robot.get_dof_positions().numpy())[0,self.joint_indices].astype(float)

    def actual_tpc(self):
        p,r = self.solver.compute_forward_kinematics('flange',self.current_q())
        return p + r @ np.array([0,0,self.length])

    def _ik(self, tpc, orientation, warm):
        ee = tpc - rotation(orientation) @ np.array([0, 0, self.length])
        q, success = self.solver.compute_inverse_kinematics(
            'flange', ee, orientation, warm_start=warm,
            position_tolerance=2e-4, orientation_tolerance=2e-3)
        p, r = self.solver.compute_forward_kinematics('flange', q)
        pe = float(np.linalg.norm(p - ee))
        re = float(np.linalg.norm(r - rotation(orientation)))
        self.max_ik_position_error = max(self.max_ik_position_error, pe)
        self.max_ik_angle_error = max(self.max_ik_angle_error, re)
        step = float(np.max(np.abs(q - warm)))
        self.max_joint_step = max(self.max_joint_step, step)
        # Lula's flag can reject a numerically valid pose; use measured FK error.
        if pe > .003 or re > .02 or step > .35:
            raise RuntimeError(f'IK path failed at {ee.tolist()}: position={pe:.6g} rotation={re:.6g} joint_step={step:.6g}, waypoint={len(self.times)}')
        return q

    def plan(self):
        self.ball_start = np.array(self.observation['targets']['ball']['position_world_m'],dtype=float)
        self.hole = np.array(self.observation['targets']['hole']['position_world_m'],dtype=float)
        self.radius = float(self.observation['targets']['ball']['geometry']['radius_m'])
        self.aim=self.observation['aim']
        self.aim_target=np.array(self.aim['target_world_m'],dtype=float)
        self.distance=float(self.aim['distance_m'])
        self.direction=np.array(self.aim['direction_world'],dtype=float)
        self.prehit = self.ball_start - (self.radius + self.clearance) * self.direction

        # EE +Z points down. Ry(pi) mounting makes the putter shaft point down
        # and its striking face (-tool X) point towards the selected inlet (or the hole when empty).
        side = np.cross([0, 0, 1], self.direction)
        desired_r = np.column_stack((self.direction, -side, [0, 0, -1]))
        desired_q = quaternion(desired_r)
        q = self.current_q()
        ee_start, r_start = self.solver.compute_forward_kinematics('flange', q)
        current_q = quaternion(r_start)
        tpc_start = ee_start + r_start @ np.array([0, 0, self.length])
        self.times = [0.0]
        self.positions = [q.copy()]
        self.tpc_targets = [tpc_start.copy()]

        def segment(end, orientation, duration, min_samples=2):
            nonlocal q, current_q, tpc_start
            n = max(min_samples, int(math.ceil(duration * 60)))
            t0 = self.times[-1]
            for i in range(1, n + 1):
                u = i / n
                a = u * u * (3 - 2 * u)
                p = tpc_start + a * (end - tpc_start)
                ori = slerp(current_q, orientation, a)
                q = self._ik(p, ori, q)
                self.times.append(t0 + duration * u)
                self.positions.append(q.copy())
                self.tpc_targets.append(p.copy())
            tpc_start, current_q = end.copy(), orientation.copy()

        hover = self.prehit + np.array([0, 0, .12])
        # Reconfigure the redundant arm before the Cartesian descent. Forcing
        # a single branch through a simultaneous position/orientation lerp
        # from the shipped default pose runs into its wrist limit.
        hover_ee = hover - desired_r @ np.array([0, 0, self.length])
        self.solver.max_num_descents = 50
        # Choose the redundant posture at the actual shot height first.
        # A valid hover branch may otherwise end at a joint limit on descent.
        prehit_ee = self.prehit - desired_r @ np.array([0, 0, self.length])
        shot_q, _ = self.solver.compute_inverse_kinematics(
            'flange', prehit_ee, desired_q, warm_start=q.copy(),
            position_tolerance=2e-4, orientation_tolerance=2e-3)
        sp, sr = self.solver.compute_forward_kinematics('flange', shot_q)
        if np.linalg.norm(sp-prehit_ee) > .003 or np.linalg.norm(sr-desired_r) > .02:
            raise RuntimeError('No IK solution for the GT prehit pose')
        hover_q, _ = self.solver.compute_inverse_kinematics(
            'flange', hover_ee, desired_q, warm_start=shot_q.copy(),
            position_tolerance=2e-4, orientation_tolerance=2e-3)
        hp, hr = self.solver.compute_forward_kinematics('flange', hover_q)
        if np.linalg.norm(hp-hover_ee) > .003 or np.linalg.norm(hr-desired_r) > .02:
            raise RuntimeError('No IK solution for the above-ball approach pose')
        self.solver.max_num_descents = 1
        q_start = q.copy()
        for i in range(1, 241):
            u = i / 240
            a = u*u*(3-2*u)
            qi = q_start + a*(hover_q-q_start)
            fp, fr = self.solver.compute_forward_kinematics('flange', qi)
            self.times.append(4*u)
            self.positions.append(qi.copy())
            self.tpc_targets.append(fp + fr @ np.array([0, 0, self.length]))
        q, tpc_start, current_q = hover_q, hover.copy(), desired_q.copy()
        hover_index=len(self.times)-1
        segment(self.prehit, desired_q, 2.0)
        descent_index=len(self.times)-1
        self.prehit_time = self.times[-1]
        segment(self.prehit, desired_q, .6)
        hold_index=len(self.times)-1
        self.strike_start = self.times[-1]
        # Straight stroke: smoothly accelerate, pass the ball, then decelerate.
        travel = self.radius + self.clearance + .16
        duration = 1.5 * travel / self.stroke_speed  # cubic peak speed
        segment(self.prehit + travel * self.direction, desired_q, duration, min_samples=120)
        self.strike_end = self.times[-1]
        self.times = np.array(self.times)
        self.positions = np.array(self.positions)
        self.tpc_targets = np.array(self.tpc_targets)
        # Solve the spatial path first, then change only its timing. Each
        # phase keeps its Cartesian path/IK branch when a requested speed is high.
        intervals=np.diff(self.times)
        boundaries=[0,hover_index,descent_index,hold_index,len(self.times)-1]
        for name,start,end in zip(['approach','descent','hold','strike'],boundaries[:-1],boundaries[1:]):
            velocities=np.diff(self.positions[start:end+1],axis=0)/intervals[start:end,None]
            scale=max(1.,float(np.max(np.abs(velocities)/(self.joint_speed_limits*self.velocity_fraction))))
            self.time_scales[name]=scale
            intervals[start:end]*=scale
        self.times=np.r_[0.,np.cumsum(intervals)]
        self.prehit_time=float(self.times[descent_index])
        self.strike_start=float(self.times[hold_index]);self.strike_end=float(self.times[-1])
        self.planned_peak_tpc_speed=self.stroke_speed/self.time_scales['strike']
        self.max_planned_joint_speed_ratio=float(np.max(np.abs(np.diff(self.positions,axis=0)/intervals[:,None])/self.joint_speed_limits))
        import omni.timeline
        timeline=omni.timeline.get_timeline_interface()
        timeline.set_end_time(max(timeline.get_end_time(),timeline.get_current_time()+self.strike_end+13))
        self.planned = True
        self.elapsed = 0.0
        print('[GolfPolicy] PLAN ' + json.dumps({
            'ball':self.ball_start.tolist(), 'hole_xy':self.hole[:2].tolist(),
            'direction':self.direction.tolist(), 'prehit_tpc':self.prehit.tolist(),
            'target_source':'scene_gt','aim':self.aim, 'ball_radius_gt_m':self.radius,
            'club_length':self.length, 'waypoints':len(self.times),
            'prehit_time':self.prehit_time, 'strike_start':self.strike_start,
            'strike_end':self.strike_end, 'max_ik_error_m':self.max_ik_position_error,
            'max_joint_step_rad':self.max_joint_step,
            'requested_peak_tpc_speed_m_s':self.stroke_speed,'planned_peak_tpc_speed_m_s':self.planned_peak_tpc_speed,
            'phase_time_scales':self.time_scales,'joint_speed_limits_rad_s':self.joint_speed_limits.tolist(),
            'max_planned_joint_speed_ratio':self.max_planned_joint_speed_ratio}), flush=True)

    def update(self, dt):
        if self.failed or self.result is not None or dt <= 0:
            return
        self.elapsed += dt
        if not self.planned:
            if self.elapsed < .3:
                return
            self.plan()
        t = self.elapsed
        phase = ('prehit' if t < self.strike_start else
                 'strike' if t < self.strike_end else 'observe')
        if phase != self.phase:
            self.phase = phase
            print(f'[GolfPolicy] PHASE={phase} t={t:.3f}',flush=True)
            if phase == 'strike':
                self.prehit_error = float(np.linalg.norm(self.actual_tpc()-self.prehit))
                print(f'[GolfPolicy] prehit_tpc_fk_error_m={self.prehit_error:.6g}',flush=True)
                if self.prehit_error>.01:raise RuntimeError(f'Prehit TPC tracking error {self.prehit_error:.4f}m exceeds 1cm; shot paused')
        q = np.array([np.interp(t,self.times,self.positions[:,j]) for j in range(7)])
        self.robot.set_dof_position_targets(q,dof_indices=self.joint_indices)
        dq = np.zeros(7)
        if t < self.strike_end:
            k=max(0,min(len(self.times)-2,np.searchsorted(self.times,t,side='right')-1))
            dq=(self.positions[k+1]-self.positions[k])/(self.times[k+1]-self.times[k])
        self.robot.set_dof_velocity_targets(dq,dof_indices=self.joint_indices)
        actual_tpc=self.actual_tpc()
        desired=np.array([np.interp(t,self.times,self.tpc_targets[:,axis]) for axis in range(3)])
        if phase=='strike':
            tracking=float(np.linalg.norm(actual_tpc-desired))
            self.max_strike_tracking_error=max(self.max_strike_tracking_error,tracking)
            # Encoders here report the response to the previous command. Keep
            # same-time lag, last-command error and geometric line error separate.
            command_error=0. if self._previous_target_tpc is None else float(np.linalg.norm(actual_tpc-self._previous_target_tpc))
            error=actual_tpc-desired
            line_error=float(np.linalg.norm(error-np.dot(error,self.direction)*self.direction))
            self.max_strike_command_tracking_error=max(self.max_strike_command_tracking_error,command_error)
            self.max_strike_line_deviation=max(self.max_strike_line_deviation,line_error)
            speed=0. if self._previous_tpc is None else float(np.linalg.norm(actual_tpc-self._previous_tpc)/dt)
            self.max_actual_tpc_speed=max(self.max_actual_tpc_speed,speed)
            measured=np.asarray(self.robot.get_dof_velocities().numpy())[0,self.joint_indices]
            self.max_actual_joint_speed_ratio=max(self.max_actual_joint_speed_ratio,float(np.max(np.abs(measured)/self.joint_speed_limits)))
            self.strike_samples.append({'t':t,'tpc_actual_m':actual_tpc.tolist(),
                'tpc_target_m':desired.tolist(),'tracking_error_m':tracking,'last_command_error_m':command_error,
                'line_deviation_m':line_error,'actual_tpc_speed_m_s':speed})
        self._previous_tpc=actual_tpc.copy();self._previous_target_tpc=desired.copy()
        if not self.samples or t-self.samples[-1]['t']>=.1:
            self.samples.append({'t':t,'phase':phase,'tpc_from_joint_fk_m':actual_tpc.tolist()})
        # Termination is time-based, independent of GT ball state or success.
        if t > self.strike_end+12:
            self.result={'target_source':'scene_gt','aim':self.aim,'terminal_reason':'fixed_observation_window_elapsed',
                'ball_gt_world_m':self.ball_start.tolist(),'hole_gt_world_m':self.hole.tolist(),
                'ball_radius_gt_m':self.radius,'stroke_speed_m_s':self.stroke_speed,
                'requested_peak_tpc_speed_m_s':self.stroke_speed,'planned_peak_tpc_speed_m_s':self.planned_peak_tpc_speed,
                'max_actual_tpc_speed_m_s':self.max_actual_tpc_speed,
                'phase_time_scales':self.time_scales,'joint_speed_limits_rad_s':self.joint_speed_limits.tolist(),
                'max_planned_joint_speed_ratio':self.max_planned_joint_speed_ratio,
                'max_actual_joint_speed_ratio':self.max_actual_joint_speed_ratio,
                'max_strike_tracking_error_m':self.max_strike_tracking_error,
                'max_strike_command_tracking_error_m':self.max_strike_command_tracking_error,
                'max_strike_line_deviation_m':self.max_strike_line_deviation,
                'manual_controls':self.manual_controls,'strike_samples':self.strike_samples,
                'max_ik_error_m':self.max_ik_position_error,'max_joint_step_rad':self.max_joint_step,
                'prehit_tpc_fk_error_m':self.prehit_error,'duration_s':t,'samples':self.samples}
            (self.output/'control_result.json').write_text(json.dumps(self.result,indent=2))
            print('[GolfPolicy] DONE '+json.dumps({k:v for k,v in self.result.items() if k!='samples'}),flush=True)


class GolfPolicyBehavior(BehaviorScript):
    def on_init(self):
        import omni.kit.app
        import importlib
        # Resolve the workspace from the opened USD, independently of the
        # GUI loader module search paths.
        project_root=str(Path(self.stage.GetRootLayer().realPath).resolve().parents[2])
        if project_root in sys.path:sys.path.remove(project_root)
        sys.path.insert(0,project_root)
        importlib.invalidate_caches()
        # Bootstrap these two local packages by filename. A running GUI can
        # retain a negative directory lookup for a newly-created project.
        for name,folder in [('golf_demo_gt_policy',Path(project_root)/'golf_demo_gt_policy'),
                            ('golf_demo_gt_policy.scripts',Path(project_root)/'golf_demo_gt_policy/scripts'),
                            ('golf_demo_gt_policy.scripts.v9',Path(project_root)/'golf_demo_gt_policy/scripts/v9')]:
            spec=importlib.util.spec_from_file_location(name,folder/'__init__.py',
                submodule_search_locations=[str(folder)])
            package=importlib.util.module_from_spec(spec)
            sys.modules[name]=package
            spec.loader.exec_module(package)
        sys.modules['golf_demo_gt_policy'].scripts=sys.modules['golf_demo_gt_policy.scripts']
        sys.modules['golf_demo_gt_policy.scripts'].v9=sys.modules['golf_demo_gt_policy.scripts.v9']
        print('[GolfTerrain] INITIALIZED '+json.dumps({'script_file':__file__,
            'workspace':project_root,'scene':self.stage.GetRootLayer().realPath}),flush=True)
        # Reopening the scene in the existing GUI must not reuse the old GT sampler.
        from golf_demo_gt_policy.scripts.v9 import compact_court
        from golf_demo_gt_policy.scripts.v9 import court_settings
        importlib.reload(compact_court)
        importlib.reload(court_settings)
        version=self.stage.GetPrimAtPath(POLICY_PATH).GetAttribute('golf:motionVersion')
        if version and version.Get() in (9,10,11):court_settings.CONFIG_PATH=Path(__file__).resolve().parents[2]/f'config/court_components_v{version.Get()}.json'
        from golf_demo_gt_policy.scripts import court_geometry
        from golf_demo_gt_policy.scripts.v9 import ball_cycle
        from golf_demo_gt_policy.scripts.v9 import court_layout
        from golf_demo_gt_policy.scripts.v9 import court_scene
        from golf_demo_gt_policy.scripts.v9 import randomize_scene
        for module in (court_geometry,ball_cycle,court_layout,court_scene,randomize_scene):importlib.reload(module)
        from golf_demo_gt_policy.scripts import ball_parameters
        from golf_demo_gt_policy.scripts import contact_physics
        from golf_demo_gt_policy.scripts import episode_evaluator
        from golf_demo_gt_policy.scripts import runtime_performance
        for module in (ball_parameters,contact_physics,episode_evaluator,runtime_performance):importlib.reload(module)
        from golf_demo_gt_policy.scripts.v9 import manual_controls
        from golf_demo_gt_policy.scripts.v9 import court_settings
        from golf_demo_gt_policy.scripts.v9 import court_controls_window
        from golf_demo_gt_policy.scripts.v9 import controls_window
        importlib.reload(manual_controls)
        version_attr=self.stage.GetPrimAtPath(POLICY_PATH).GetAttribute('golf:motionVersion')
        self.motion_version=version_attr.Get() if version_attr and version_attr.Get() else 3
        if self.motion_version in (4,9,10,11):
            manual_controls.CONFIG_PATH=Path(__file__).resolve().parents[2]/f'config/manual_controls_v{self.motion_version}.json'
        importlib.reload(court_controls_window)
        importlib.reload(controls_window)
        # The scene may originate from the ball-initial-velocity demo. Author
        # this branch's stroke settings before the panel reads scene metadata.
        manual_controls.apply(self.stage)
        self._panel=None
        self.controller=None;self.evaluator=None;self.observer=None;self.moving_ball=None
        self.replay=None
        self._tracking_window=None
        self._last_sim_time=self.timeline.get_current_time()
        self.episode=0;self._state='idle';self._frames_left=0
        self._snapshot=None;self.error=None
        self._updates=omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._advance_lifecycle,name='GolfGT lifecycle')
        self._stage_closed=None
        if self.motion_version in (4,9,10,11):
            import carb.eventdispatcher,omni.usd
            self._stage_closed=carb.eventdispatcher.get_eventdispatcher().observe_event(
                observer_name='V4 release lifecycle on stage close',
                event_name=omni.usd.get_context().stage_event_name(omni.usd.StageEventType.CLOSED),
                on_event=self._on_stage_closed)
        self._panel=controls_window.GolfControlsWindow(self)
        removed=runtime_performance.remove_legacy_render_products(self.stage)
        print('[GolfPerformance] removed_unused_render_products='+str(removed),flush=True)
        if self.motion_version==9:
            from golf_demo_gt_policy.scripts.v9 import vision_course_observation
            importlib.reload(vision_course_observation)
            self.observer=vision_course_observation.CourseObservation(self.stage)
        if self.motion_version in (10,11):
            from golf_demo_gt_policy.scripts.v9 import wrist_swing_controller
            from golf_demo_gt_policy.scripts.v10 import (
                review, timing, tracking, tracking_window,
                vision_course_observation, vision_swing_controller,
            )
            # The same Kit process can reopen v10 with these modules still loaded.
            for module in (wrist_swing_controller,timing,tracking,tracking_window,review,
                           vision_course_observation,vision_swing_controller):
                importlib.reload(module)
            if self.motion_version==11:
                from golf_demo_gt_policy.scripts.v11 import incoming_ball, tracking as incoming_tracking
                from golf_demo_gt_policy.scripts.v11 import vision_swing_controller as incoming_swing_controller
                for module in (incoming_ball,incoming_tracking,incoming_swing_controller):
                    importlib.reload(module)
            self.observer=vision_course_observation.CourseObservation(self.stage)
            if self.motion_version==10:
                tracking_window.hide_legacy_v10_window()
            self._tracking_window=tracking_window.TrackingWindow(self.motion_version)

    def on_play(self):
        self._last_sim_time=self.timeline.get_current_time()
        if self._state=='ready':
            self._state='observing'
            self.observer.start(self.episode-1,self.timeline.get_current_time(),self.moving_ball)
        elif self._state=='observing' or self.controller is not None:
            return
        else:
            self.error=None;self._state='request_stop'
            if self.motion_version==9:
                from golf_demo_gt_policy.scripts.v9.replay import ReplayRecorder
                self.replay = ReplayRecorder()
                self._record_replay()
            print('[GolfRandom] PREPARE_REQUESTED',flush=True)

    def _advance_lifecycle(self,event):
        try:
            self._advance_policy_lifecycle(event)
        finally:
            self._record_replay()
        if self.motion_version in (10,11) and self.observer is not None and self.observer.tracking is not None:
            from golf_demo_gt_policy.scripts.v10.tracking_window import display_decision
            tracking = self.observer.tracking
            decision = self.controller.decision if self.controller else {
                'stage':'Observe course','allowed':False,'reason':self.observer.phase}
            if self.error:
                decision = {'stage':'Stopped','allowed':False,'reason':self.error}
            now = self.timeline.get_current_time()
            decision = display_decision(self.controller,tracking,decision,now,self.motion_version)
            if self.observer.review is not None:
                phase = self.controller.phase if self.controller else self.observer.phase
                try:
                    self.observer.review.append(tracking,decision,now,phase)
                    if self.controller is not None and self.controller.result is not None:
                        self.observer.finish_review()
                except Exception as exc:
                    print('[GolfV10Replay] Recording error: '+str(exc),flush=True)
                    self.observer.finish_review()
            if self._tracking_window is not None:
                self._tracking_window.update(tracking,decision)

    def _record_replay(self, reason=None):
        if self.replay is None or self.replay.closed:
            return
        try:
            if reason:
                self.replay.finish(self.error or reason,self.timeline.get_current_time())
            else:
                self.replay.tick(self)
        except Exception as exc:
            print('[GolfReplayV9] Recording error: '+str(exc),flush=True)
            if not self.replay.closed:
                self.replay.pool.shutdown(wait=False)
            self.replay = None

    def _advance_policy_lifecycle(self,event):
        import importlib
        try:
            if self.motion_version in (9,10,11) and self.observer is not None:self.observer.worker.poll()
            if self._state=='request_stop':
                self._state='preparing';self._frames_left=2
                self.timeline.stop()
                print('[GolfRandom] PREPARING: timeline stopped',flush=True)
                return
            if self._state=='observing':
                observation=self.observer.update(self.timeline.get_current_time(),self.timeline.is_playing())
                if observation is not None:
                    if self.motion_version==9:
                        from golf_demo_gt_policy.scripts.v9 import wrist_swing_controller
                        importlib.reload(wrist_swing_controller)
                        from golf_demo_gt_policy.scripts.v9 import vision_swing_controller
                        importlib.reload(vision_swing_controller)
                        self.controller=vision_swing_controller.VisionSwingController(self.stage,observation,self.layout['court_layout'],self.moving_ball)
                    elif self.motion_version==11:
                        from golf_demo_gt_policy.scripts.v11.vision_swing_controller import IncomingSwingController
                        self.controller=IncomingSwingController(self.stage,observation,self.observer.tracking,self._v11_release)
                    elif self.motion_version==10:
                        from golf_demo_gt_policy.scripts.v10.vision_swing_controller import VisionSwingController
                        self.controller=VisionSwingController(self.stage,observation,self.observer.tracking,
                            self.observer.gate_prior,None)
                    elif self.motion_version==4:
                        from golf_demo_gt_policy.scripts.v9 import wrist_swing_controller
                        import importlib
                        importlib.reload(wrist_swing_controller)
                        self.controller=wrist_swing_controller.WristSwingController(self.stage,observation)
                    else:
                        self.controller=PuttingController(self.stage,observation)
                    from golf_demo_gt_policy.scripts.episode_evaluator import EpisodeEvaluator
                    self.evaluator=EpisodeEvaluator(self.stage,observation,self.observer.output)
                    self._last_sim_time=self.timeline.get_current_time()
                    self._state='running'
                    print('['+('GolfVisionV'+str(self.motion_version) if self.motion_version in (9,10,11) else 'GolfGT')+'] RUNNING: planning towards the first inlet',flush=True)
                return
            if self._state not in ('preparing','settling','restoring'):return
            self._frames_left-=1
            if self._frames_left>0:return
            from golf_demo_gt_policy.scripts.v9.randomize_scene import randomize_scene,capture_initial_layout,restore_initial_layout
            if self._state=='preparing':
                self.layout=randomize_scene(self.stage,self.episode)
                self.episode+=1
                from golf_demo_gt_policy.scripts.v9.ball_cycle import MovingBall, choose_offset
                center = [*self.layout['ball_xy'],self.layout['ball_radius']]
                if self.motion_version==11:
                    from golf_demo_gt_policy.scripts.v11.incoming_ball import IncomingBall
                    self.moving_ball = IncomingBall(self.stage,self.layout)
                elif self.motion_version==10:
                    # Only the environment receives the door's initial phase.
                    rng=np.random.default_rng(self.layout['seed']+self.episode if self.layout['seed']>=0 else None)
                    for gate in self.layout['court_layout'].get('dynamic_gates',[]):
                        prim=self.stage.GetPrimAtPath('/World/CourtComponents/'+gate['id'])
                        period=prim.GetAttribute('gate:period_s').Get()
                        prim.GetAttribute('gate:phase_offset_s').Set(float(rng.uniform(0.,period)))
                else:
                    config_path = Path(__file__).resolve().parents[2]/'config/gate_timing_v9.json'
                    timing = json.loads(config_path.read_text())
                    offset = choose_offset(self.stage,self.layout['court_layout'],timing)
                    self.moving_ball = MovingBall(self.stage,center,offset)
                if self.observer is None:
                    if self.motion_version==9:
                        from golf_demo_gt_policy.scripts.v9 import vision_course_observation
                        importlib.reload(vision_course_observation)
                        self.observer=vision_course_observation.CourseObservation(self.stage)
                    else:
                        from golf_demo_gt_policy.scripts.gt_observation import GTObservation
                        self.observer=GTObservation(self.stage)
                if self.motion_version in (9,10,11):self.observer.prepare_priors()
                self._state='settling';self._frames_left=2
            elif self._state=='settling':
                self._snapshot=capture_initial_layout(self.stage)
                self._state='ready';self.timeline.set_current_time(0)
                print('[GolfRandom] PREPARED: resuming for '+('RGB-D observation' if self.motion_version in (9,10,11) else 'GT snapshot'),flush=True)
                self.timeline.play()
            elif self._state=='restoring':
                if self.timeline.is_stopped() and self._snapshot is not None:
                    restore_initial_layout(self.stage,self._snapshot)
                    print('[GolfRandom] STOP_RESTORED: complete episode initial layout',flush=True)
                self._state='idle'
        except Exception as exc:
            self.error=str(exc);self._state='failed'
            if self.observer is not None:self.observer.cancel()
            self.timeline.pause()
            print('[GolfVisionV9] FAILED: '+str(exc),flush=True)
            import traceback
            traceback.print_exc()
            if self.motion_version not in (9,10,11):raise

    def _v11_release(self, shot_direction):
        return self.moving_ball.release(self.timeline.get_current_time(),shot_direction)

    def on_stop(self):
        if self._state not in ('preparing','settling'):
            self._record_replay('用户停止')
        if self.motion_version in (4,9,10,11) and self.controller is not None:self.controller.cancel_planning()
        self.controller=None;self.evaluator=None;self.moving_ball=None
        if self.observer is not None:self.observer.cancel()
        if self._tracking_window is not None:
            self._tracking_window.reset()
        if self._state in ('preparing','settling'):return
        if self._snapshot is None:self._state='idle'
        else:self._state='restoring';self._frames_left=2

    def _on_stage_closed(self,event):
        self._record_replay('场景关闭')
        if self.controller is not None:self.controller.cancel_planning()
        self.controller=None;self.evaluator=None;self.moving_ball=None
        if self.observer is not None:
            if self.motion_version in (9,10,11):self.observer.destroy();self.observer=None
            else:self.observer.cancel()
        if self._tracking_window is not None:self._tracking_window.close();self._tracking_window=None
        self._snapshot=None;self._state='idle';self._updates=None;self._stage_closed=None

    def on_destroy(self):
        self._record_replay('场景关闭')
        self._stage_closed=None
        if self.motion_version in (4,9,10,11) and self.controller is not None:self.controller.cancel_planning()
        if self._panel is not None:
            self._panel.destroy();self._panel=None
        self._updates=None
        if self.observer is not None:self.observer.destroy()
        if self._tracking_window is not None:self._tracking_window.close();self._tracking_window=None

    def on_update(self,current_time,delta_time):
        try:
            now=self.timeline.get_current_time();dt=max(0.,now-self._last_sim_time);self._last_sim_time=now
            if self.moving_ball is not None and self.motion_version!=11:
                self.moving_ball.update(now)
            if self.motion_version in (10,11) and self.observer is not None and self.observer.tracking is not None and dt>0:
                if self.motion_version==11:
                    self.observer.tracking.update(now,ball_active=(
                        self.controller is None or self.controller.strike_command is None))
                else:
                    self.observer.tracking.update(now)
            if self.controller is None:
                return
            self.controller.update(dt)
            if self.evaluator is not None:self.evaluator.update(self.controller,dt)
        except Exception as exc:
            if self.controller is not None:self.controller.failed=True
            self.error=str(exc);self._state='failed'
            self.timeline.pause()
            print('[GolfGT] CONTROL_FAILED: '+str(exc),flush=True)
            # The controller error is handled: retain on_update for Stop/Play.
            # Kit permanently disables this callback if the error escapes.
            if self.motion_version not in (4,9,10,11):raise
