"""Read-only outcome diagnostics; separate from the GT target snapshot."""
import json
import numpy as np
from pxr import Gf, UsdGeom
from isaacsim.core.experimental.prims import RigidPrim


class EpisodeEvaluator:
    def __init__(self,stage,observation,output):
        self.stage=stage;self.output=output
        self.ball=RigidPrim('/World/Sphere')
        self.flange=RigidPrim('/World/flexiv_rizon4/flange')
        self.hole=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(
            stage.GetPrimAtPath('/World/GolfCup')).ExtractTranslation())
        self.ball_start=self.ball_position()
        self.estimated_ball=np.array(observation['targets']['ball']['position_world_m'])
        self.estimated_hole=np.array(observation['targets']['hole']['position_world_m'])
        self.ball_error=float(np.linalg.norm(self.estimated_ball-self.ball_start))
        self.hole_error=float(np.linalg.norm(self.estimated_hole[:2]-self.hole[:2]))
        self.best_distance=float('inf');self.max_horizontal_speed=0.
        self.dwell=0.;self.success=False;self.strike_ball=None
        self.max_joint_motion=0.;self.initial_q=None;self.initial_flange=None
        self.max_visible_flange_motion=0.;self.max_fk_flange_error=0.;self.max_mount_error=0.
        self.samples=[];self.result=None
        self.entry_measurements=[];self.entry_misses=[];self._previous_ball_sample=None
        layout=json.loads(stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:courtLayout').Get())
        self.component_gates=layout['components']

    def ball_position(self):
        return np.asarray(self.ball.get_world_poses()[0].numpy())[0].astype(float)

    def update(self,controller,dt):
        if not controller.planned or self.result is not None:return
        p=self.ball_position()
        linear_state,angular_state=self.ball.get_velocities()
        velocity=np.asarray(linear_state.numpy())[0]
        angular=np.asarray(angular_state.numpy())[0]
        # Read-only gate measurement: interpolate the two control-frame samples
        # bracketing entry. It is never used to command or terminate the shot.
        gate_index=len(self.entry_measurements)
        if gate_index<len(self.component_gates) and self._previous_ball_sample is not None:
            gate=self.component_gates[gate_index];entry=np.array(gate['entry_xy_m']);direction=np.array(gate['entry_direction_xy'])
            old=self._previous_ball_sample
            s0=float((old['p'][:2]-entry)@direction);s1=float((p[:2]-entry)@direction)
            if s0<0<=s1:
                alpha=-s0/(s1-s0);crossing=old['p']+alpha*(p-old['p'])
                prim=self.stage.GetPrimAtPath('/World/CourtComponents/'+gate['name'])
                parameters=json.loads(prim.GetAttribute('court:parameters').Get())['parameters']
                lateral=float(abs((crossing[0]-entry[0])*direction[1]-(crossing[1]-entry[1])*direction[0]))
                width=parameters.get('lane_width_m',parameters.get('width_m',2*controller.radius+.008))
                within=lateral<max(0.,width/2-controller.radius)+.001
                if gate['name']=='arc_barrier':
                    # An arc wall has one open cavity, not a two-rail lane.
                    # On the inlet plane, use the real ball-center clearance
                    # inside that cavity rather than inventing a lane width.
                    matrix=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
                    center=np.array(matrix.Transform(Gf.Vec3d(0.,parameters['radius_m'],0.)))[:2]
                    inner=parameters['radius_m']-parameters['wall_thickness_m']/2-controller.radius
                    within=np.linalg.norm(crossing[:2]-center)<inner+.001
                at_height=abs(crossing[2]-controller.radius)<.003
                if within and at_height:
                    v=old['v']+alpha*(velocity-old['v']);w=old['w']+alpha*(angular-old['w'])
                    height=float((.5*(v@v)+.2*controller.radius**2*(w@w))/9.81)
                    self.entry_measurements.append({'component':gate['name'],
                        'speed_m_s':float(np.linalg.norm(v)),'angular_speed_rad_s':float(np.linalg.norm(w)),
                        'ideal_total_energy_height_upper_bound_m':height,
                        'first_peak_height_m':float(parameters.get('rise_m',0.)),
                        'lateral_error_m':lateral,'sample_interval_s':controller.elapsed-old['t'],
                        'time_s':old['t']+alpha*(controller.elapsed-old['t'])})
                else:
                    self.entry_misses.append({'component':gate['name'],'lateral_error_m':lateral,
                        'position_m':crossing.tolist(),'within_aperture':bool(within),
                        'at_entry_height':bool(at_height),'time_s':controller.elapsed})
        self._previous_ball_sample={'p':p.copy(),'v':velocity.copy(),'w':angular.copy(),'t':controller.elapsed}
        self.max_horizontal_speed=max(self.max_horizontal_speed,float(np.linalg.norm(velocity[:2])))
        distance=float(np.linalg.norm(p[:2]-self.hole[:2]));self.best_distance=min(self.best_distance,distance)
        hole_radius=float(self.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:holeRadius').Get())
        in_cup=distance<hole_radius and p[2]<-2*controller.radius
        self.dwell=self.dwell+dt if in_cup else 0.
        self.success=self.success or self.dwell>=1.
        if controller.phase=='strike' and self.strike_ball is None:self.strike_ball=p.copy()
        q=controller.current_q()
        if self.initial_q is None:self.initial_q=q.copy()
        self.max_joint_motion=max(self.max_joint_motion,float(np.max(np.abs(q-self.initial_q))))
        cache=UsdGeom.XformCache()
        flange=cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath('/World/flexiv_rizon4/flange'))
        visible=np.array(flange.ExtractTranslation())
        if self.initial_flange is None:self.initial_flange=visible.copy()
        self.max_visible_flange_motion=max(self.max_visible_flange_motion,float(np.linalg.norm(visible-self.initial_flange)))
        fk,_=controller.solver.compute_forward_kinematics('flange',q)
        self.max_fk_flange_error=max(self.max_fk_flange_error,float(np.linalg.norm(fk-visible)))
        mount=Gf.Matrix4d(1);mount.SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(),180))
        putter=cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath('/World/golf_putter'))
        self.max_mount_error=max(self.max_mount_error,float(np.max(np.abs(np.array(putter)-np.array(mount*flange)))))
        if not self.samples or controller.elapsed-self.samples[-1]['t']>=.1:
            self.samples.append({'t':controller.elapsed,'phase':controller.phase,'ball_world_m':p.tolist(),
                                 'ball_horizontal_speed_m_s':float(np.linalg.norm(velocity[:2])),
                                 'ball_velocity_m_s':velocity.tolist(),'ball_angular_velocity_rad_s':angular.tolist()})
        if controller.result is not None:
            self.result={
                'usage':'independent evaluation only; does not affect control or termination',
                'in_cup':bool(self.success and in_cup),'ball_start_world_m':self.ball_start.tolist(),
                'ball_final_world_m':p.tolist(),'hole_gt_xy_m':self.hole[:2].tolist(),
                'ball_snapshot_error_m':self.ball_error,'hole_snapshot_error_xy_m':self.hole_error,
                'best_hole_distance_m':self.best_distance,'max_ball_horizontal_speed_m_s':self.max_horizontal_speed,
                'prehit_ball_displacement_xy_m':float(np.linalg.norm((self.strike_ball-self.ball_start)[:2])) if self.strike_ball is not None else None,
                'strike_forward_displacement_m':float(np.dot(p-self.ball_start,controller.direction)),
                'max_joint_motion_rad':self.max_joint_motion,'visible_flange_motion_m':self.max_visible_flange_motion,
                'max_fk_flange_error_m':self.max_fk_flange_error,'max_mount_matrix_error':self.max_mount_error,
                'controller':controller.result,'samples':self.samples}
            self.result['component_entry_measurements']=self.entry_measurements
            self.result['component_entry_misses']=self.entry_misses
            self.result['simulation_physics']=json.loads(self.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:simulationPhysics').Get())
            (self.output/'episode_evaluation.json').write_text(json.dumps(self.result,indent=2))
            print('[GolfEval] RESULT '+json.dumps({k:v for k,v in self.result.items() if k!='samples'}),flush=True)
