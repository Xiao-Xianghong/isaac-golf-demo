"""V4: slow preparation, one near-wrist driver, unchanged real ball contact."""
from pathlib import Path
import json,os,subprocess,math,time
import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from golf_demo_gt_policy.scripts.v9.golf_policy import PuttingController,world_pose,rotation
from golf_demo_gt_policy.scripts.v9.wrist_kinematics import WristKinematics, sample_trajectory

class WristSwingController(PuttingController):
    def __init__(self,stage,observation):
        super().__init__(stage,observation)
        self.ball=RigidPrim('/World/Sphere') if observation.get('source')=='scene_gt' else None;self.measured_impact_speed=None;self.planned_impact_speed=0.
        self.max_non_swing_joint_motion=0.;self.driver=4;self.mode='wrist_swing_v4'
        self._prehit_checked=False;self._swing_reference=None
        self._worker=None;self._planner_log=None;self.planning_started=None;self.phase="planning"

    def planning_scene(self):
        from golf_demo_gt_policy.scripts.v9 import court_settings
        return json.loads(self.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:courtLayout').Get()),court_settings.settings()

    def _start_planning(self):
        self.ball_start=np.array(self.observation['targets']['ball']['position_world_m'],dtype=float)
        self.hole=np.array(self.observation['targets']['hole']['position_world_m'],dtype=float)
        self.radius=float(self.observation['targets']['ball']['geometry']['radius_m'])
        self.aim=self.observation['aim'];self.direction=np.array(self.aim['direction_world']);self.aim_target=np.array(self.aim['target_world_m'])
        self.prehit=self.ball_start-(self.radius+self.clearance)*self.direction
        bp,bq=world_pose(self.stage,'/World/flexiv_rizon4');self.kin=WristKinematics(bp,rotation(bq),self.length)
        current=self.current_q();p,t=self.kin.fk(current);lula_p,lula_r=self.solver.compute_forward_kinematics('flange',current)
        if np.linalg.norm(t[:3,3]-lula_p)>.00001 or np.linalg.norm(t[:3,:3]-lula_r)>.00001:
            raise RuntimeError('V4 URDF FK and native motion solver disagree; swing not started.')
        scene,geometry=self.planning_scene()
        request={'base_position':bp.tolist(),'base_rotation':rotation(bq).tolist(),'length':self.length,
            'ball':self.ball_start.tolist(),'direction':self.direction.tolist(),'q':current.tolist(),'ball_radius':self.radius,
            'clearance':self.clearance,'impact_speed':self.stroke_speed,'joint_speed_limits':self.joint_speed_limits.tolist(),
            'joint_fraction':self.velocity_fraction,'swing_joint':5,'swing_joints':[5,6],
            'layout':scene,'components':geometry}
        version=self.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:motionVersion').Get()
        if version in (10,11):
            request.update(swing_joint=6,swing_joints=[6,5],optimize_preparation=True,
                           preparation_speed_fraction=.95, approach_ik_step_m=.004,
                           backswing_acceleration_rad_s2=28.)
            request['stationary_ball' if version==10 else 'incoming_ball'] = True
        input_path=self.output/'swing_planning_request.json';output_path=self.output/'swing_plan.json'
        input_path.write_text(json.dumps(request,indent=2)+'\n')
        root=Path(__file__).resolve().parents[2];env=os.environ.copy()
        for name in ['PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH']:env.pop(name,None)
        python=root.parent/'envs/text_perception/bin/python'
        self._plan_path=output_path;self._log_path=self.output/'swing_planning.log'
        self._planner_log=self._log_path.open('w')
        self._worker=subprocess.Popen([str(python),str(root/'scripts/v9/wrist_swing_worker.py'),str(input_path),str(output_path)],
            env=env,stdout=self._planner_log,stderr=subprocess.STDOUT)
        self.planning_started=time.monotonic()
        import omni.timeline
        timeline=omni.timeline.get_timeline_interface()
        timeline.set_end_time(max(timeline.get_end_time(),timeline.get_current_time()+120.))
        print('[GolfSwingV4] PLANNING J5/J6 '+str(self._log_path),flush=True)

    def cancel_planning(self):
        if self._worker is not None:
            if self._worker.poll() is None:
                self._worker.terminate()
                try:self._worker.wait(timeout=2)
                except subprocess.TimeoutExpired:self._worker.kill();self._worker.wait()
            self._worker=None
        if self._planner_log is not None:self._planner_log.close();self._planner_log=None

    def plan(self):
        if self._worker is None:
            self._start_planning();return
        code=self._worker.poll()
        if code is None:
            if time.monotonic()-self.planning_started>90:
                self.cancel_planning();raise RuntimeError('Wrist planning exceeded 90s; see swing_planning.log.')
            return
        self._planner_log.close();self._planner_log=None
        if code:
            lines=self._log_path.read_text().strip().splitlines()
            raise RuntimeError('V4 wrist planning failed: '+(lines[-1] if lines else 'see swing_planning.log'))
        output_path=self._plan_path
        self.swing=json.loads(output_path.read_text());self.driver=self.swing['driver'];self.neutral_q=np.array(self.swing['neutral_q'])
        self.strike_start=self.swing['strike_start'];self.strike_end=self.swing['strike_end']
        self.planned_impact_speed=self.swing['planned_impact_speed_m_s'];self.planned_peak_tpc_speed=self.swing['planned_peak_speed_m_s']
        self.max_planned_joint_speed_ratio=self.swing['max_planned_joint_speed_ratio'];self.time_scales={'strike':self.stroke_speed/self.planned_impact_speed}
        self.elapsed=0.;self.planned=True
        import omni.timeline
        timeline=omni.timeline.get_timeline_interface();timeline.set_end_time(max(timeline.get_end_time(),self.strike_end+13))
        print('[GolfSwingV4] PLAN '+json.dumps({k:v for k,v in self.swing.items() if k!='segments'}),flush=True)

    def desired(self,t):
        return sample_trajectory(self.swing['segments'],t)

    def wait_for_release(self):
        return False

    def before_command(self,phase):
        pass

    def update(self,dt):
        if self.failed or self.result is not None or dt<=0:return
        self.elapsed+=dt
        if not self.planned:
            if self.elapsed<.3:return
            self.plan()
            if not self.planned:return
        if self.phase == "back_hold" and self.elapsed >= self.strike_start and self.wait_for_release():
            self.elapsed = self.strike_start
        target,dq,phase=self.desired(self.elapsed)
        if phase!=self.phase:
            self.phase=phase;print(f'[GolfSwingV4] PHASE={phase} t={self.elapsed:.3f}',flush=True)
            if phase=='backswing':
                self.prehit_error=float(np.linalg.norm(self.actual_tpc()-self.prehit));self._prehit_checked=True
                if self.prehit_error>.005:raise RuntimeError(f'V4 2cm prehit tracking error is {self.prehit_error:.4f}m; swing paused.')
            if phase=='strike':
                actual=self.current_q();back=np.array(self.swing['segments'][-1]['q_path'][0])
                if np.max(np.abs(actual-back))>.025:raise RuntimeError('V4 backswing hold has not settled; forward swing paused.')
        self.before_command(phase)
        self.robot.set_dof_position_targets(target,dof_indices=self.joint_indices)
        self.robot.set_dof_velocity_targets(dq,dof_indices=self.joint_indices)
        q=self.current_q();point=self.actual_tpc();wanted,_=self.kin.fk(target)
        velocities=np.asarray(self.robot.get_dof_velocities().numpy())[0,self.joint_indices]
        if phase in ('backswing','back_hold','strike','observe'):
            fixed=np.arange(7)!=self.driver
            self.max_non_swing_joint_motion=max(self.max_non_swing_joint_motion,float(np.max(np.abs(q[fixed]-self.neutral_q[fixed]))))
        if phase=='strike':
            self.max_actual_joint_speed_ratio=max(self.max_actual_joint_speed_ratio,float(np.max(np.abs(velocities)/self.joint_speed_limits)))
            _,_,origins,axes,_=self.kin.fk(q,True)
            v=sum((np.cross(a,point-o)*w for a,o,w in zip(axes,origins,velocities)),start=np.zeros(3))
            speed=float(np.linalg.norm(v));self.max_actual_tpc_speed=max(self.max_actual_tpc_speed,speed)
            tracking=float(np.linalg.norm(point-wanted));self.max_strike_tracking_error=max(self.max_strike_tracking_error,tracking)
            side=np.cross([0.,0.,1.],self.direction);plane_error=float(abs((point-self.prehit)@side))
            self.max_strike_line_deviation=max(self.max_strike_line_deviation,plane_error)
            ball_speed=None
            if self.ball is not None:
                linear,_=self.ball.get_velocities();ball_speed=float(np.linalg.norm(linear.numpy()[0]))
            contact_observed=ball_speed is not None and ball_speed>.05
            contact_predicted=self.ball is None and self.elapsed>=self.swing['impact_time_s']
            if self.measured_impact_speed is None and (contact_observed or contact_predicted):
                self.measured_impact_speed=speed
            self.strike_samples.append({'t':self.elapsed,'q_actual_rad':q.tolist(),'q_target_rad':target.tolist(),
                'dq_actual_rad_s':velocities.tolist(),'tpc_actual_m':point.tolist(),'tpc_target_m':wanted.tolist(),
                'actual_tpc_speed_m_s':speed,'plane_error_m':plane_error,'tracking_error_m':tracking,'ball_speed_m_s':ball_speed})
        if not self.samples or self.elapsed-self.samples[-1]['t']>=.1:
            self.samples.append({'t':self.elapsed,'phase':phase,'tpc_from_joint_fk_m':point.tolist()})
        if self.elapsed>self.strike_end+12:
            self.result={'mode':self.mode,'target_source':self.observation['source'],'aim':self.aim,
                'terminal_reason':'fixed_observation_window_elapsed','prehit_ball_surface_gap_m':self.clearance,
                'requested_impact_speed_m_s':self.stroke_speed,'planned_impact_speed_m_s':self.planned_impact_speed,
                'measured_impact_speed_m_s':self.measured_impact_speed,'measurement_note':'encoder speed at predicted contact time' if self.ball is None else 'encoder-derived speed at first control sample observing moving ball',
                'actual_peak_tpc_speed_m_s':self.max_actual_tpc_speed,'swing_joint':self.driver+1,
                'max_non_swing_joint_motion_rad':self.max_non_swing_joint_motion,
                'max_actual_joint_speed_ratio':self.max_actual_joint_speed_ratio,'max_plane_error_m':self.max_strike_line_deviation,
                'prehit_tpc_fk_error_m':self.prehit_error,'swing_plan':self.swing,'strike_samples':self.strike_samples}
            (self.output/'control_result.json').write_text(json.dumps(self.result,indent=2)+'\n')
            print('[GolfSwingV4] DONE '+json.dumps({k:v for k,v in self.result.items() if k not in ('swing_plan','strike_samples')}),flush=True)
