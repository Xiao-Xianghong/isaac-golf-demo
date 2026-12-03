"""Read-only attempt recorder, with bounded JPEG I/O outside the control loop."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


PHASES = {
    'request_stop':'布置场景', 'preparing':'布置场景', 'settling':'布置场景',
    'warming':'相机预热', 'inference':'视觉推理', 'ready':'待启动',
    'planning':'IK 规划', 'prepare_wait':'等待准备窗口', 'prepare':'高位接近',
    'descent':'下放', 'prehit_hold':'预击球停顿', 'backswing':'后摆',
    'back_hold':'后摆等待', 'strike':'前挥', 'observe':'击球后观察',
    'failed':'失败', 'idle':'待机', 'running':'控制启动',
}


def encode_frame(path, rgb):
    image = Image.fromarray(rgb)
    image.thumbnail((1280, 720), Image.Resampling.LANCZOS)
    image.save(path, quality=86)


def write_replay(folder, data):
    # Inline metadata works under file:// without a server or a fetch request.
    data['frames'] = [frame for frame in data['frames'] if (folder/frame['file']).is_file()]
    template = Path(__file__).with_name('replay.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    (folder/'replay.html').write_text(template.replace('/* RUN_DATA */',payload),encoding='utf-8')
    print('[GolfReplayV9] '+str(folder/'replay.html'),flush=True)


class ReplayRecorder:
    def __init__(self):
        self.started = time.monotonic()
        self.folder = None
        self.phase = None
        self.phases = []
        self.frames = []
        self.events = {}
        self.decision = None
        self.last_plan = None
        self.gates = []
        self.last_sim = None
        self.last_tick_sim = 0.
        self.next_frame = self.started
        self.closed = False
        self.previous_ball = None
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='golf-replay')
        self.writes = []

    def bind(self, behavior):
        self.folder = behavior.observer.output/'replay'
        (self.folder/'frames').mkdir(parents=True,exist_ok=True)
        from golf_demo_gt_policy.scripts.configure_observation_camera import calibration
        from golf_demo_gt_policy.scripts.coordinate_frames import CoordinateFrames
        self.camera = CoordinateFrames(calibration(behavior.stage))
        self.center = behavior.moving_ball.center.copy()
        self.ball_offset = behavior.moving_ball.offset
        for gate in behavior.layout['court_layout'].get('dynamic_gates', []):
            path = '/World/CourtComponents/'+gate['id']
            prim = behavior.stage.GetPrimAtPath(path)
            keys = ('width_m','door_height_m','door_thickness_m','clear_height_m',
                    'period_s','phase_offset_s','open_fraction','closed_fraction','closed_gap_m','lift_m')
            params = {key:float(prim.GetAttribute('gate:'+key).Get()) for key in keys}
            self.gates.append((gate,params,path))
        if self.gates:
            gate,p,_ = self.gates[0]
            self.gate_pixel = self.project([*gate['translation_xy_m'],p['clear_height_m']/2])
        else:
            self.gate_pixel = None

    def project(self, point):
        pixel = self.camera.project(self.camera.transform_points(point,'world','camera'))
        return (pixel/[self.camera.width,self.camera.height]).tolist()

    def tick(self, behavior):
        wall = time.monotonic()
        now = float(behavior.timeline.get_current_time())
        self.last_tick_sim = max(self.last_tick_sim,now)
        controller = behavior.controller
        observer = behavior.observer
        phase = behavior._state
        if phase=='observing':
            phase = observer.phase
        if controller and phase=='running':
            phase = controller.phase
            if phase=='prepare' and controller.elapsed<0:
                phase = 'prepare_wait'
        if phase!=self.phase:
            self.phase = phase
            phase_time = 0. if phase in ('request_stop','preparing','settling','ready') else now
            self.phases.append({'label':PHASES.get(phase,phase),'key':phase,
                                'sim_s':phase_time,'wall_s':wall-self.started})
            if phase=='prepare' and 'arm_start' not in self.events:
                self.events['arm_start'] = now
        if 'arm_start' in self.events and behavior.evaluator is not None:
            if behavior.evaluator.max_joint_motion>.002:
                self.events.setdefault('arm_motion',now)
        if controller:
            plan = getattr(controller,'release_plan',None)
            if plan and plan!=self.last_plan:
                self.last_plan = dict(plan)
                self.decision = json.loads(json.dumps(plan))
                self.decision['earliest_release_s'] = 2*plan['release_s']-plan['latest_release_s']
        if self.folder is None and behavior.moving_ball is not None and observer and observer.phase=='warming':
            self.bind(behavior)
        if self.folder is not None:
            ball = self.observe_ball(behavior,now) if behavior.moving_ball.released else None
            if (self.last_sim is None or now >= self.last_sim+.099) and wall>=self.next_frame:
                self.capture(behavior,ball if ball is not None else self.observe_ball(behavior,now),now,wall)
        if behavior.error:
            self.finish(behavior.error,now)
        elif controller and controller.result is not None:
            outcome = behavior.evaluator.result if behavior.evaluator is not None else None
            reason = ('入洞' if outcome['in_cup'] else '观察结束，未入洞') if outcome else '尝试结束'
            self.finish(reason,now)

    def observe_ball(self, behavior, now):
        moving = behavior.moving_ball
        if not moving.released:
            if moving.view is not None:
                return moving.position()
            return self.center
        # The existing evaluator already samples the dynamic ball in PhysX.
        evaluator = behavior.evaluator
        reading = evaluator._previous_ball_sample if evaluator is not None else None
        if reading is None:
            return self.center
        ball = reading['p']
        if np.linalg.norm(reading['v'][:2])>.05:
            self.events.setdefault('impact',now)
        if 'impact' in self.events and self.gates and self.previous_ball is not None:
            gate,p,_ = self.gates[0]
            last_t,last_ball = self.previous_ball
            delta = ball[:2]-gate['translation_xy_m']
            previous = last_ball[:2]-gate['translation_xy_m']
            axis = np.asarray(gate['entry_direction_xy'])
            across = np.array([-axis[1],axis[0]])
            half = self.center[2]+p['door_thickness_m']/2
            a,b = float(previous@axis),float(delta@axis)
            for name,limit in [('gate_entry',-half),('gate_exit',half)]:
                if a<limit<=b:
                    fraction = (limit-a)/(b-a)
                    crossing = previous+fraction*(delta-previous)
                    if abs(crossing@across)<p['width_m']/2:
                        self.events.setdefault(name,last_t+fraction*(now-last_t))
        self.previous_ball = (now,ball.copy())
        return ball

    def capture(self, behavior, ball, now, wall):
        self.next_frame = wall+.09
        self.writes = [job for job in self.writes if not job.done() or job.result()]
        if len(self.writes)>=3:
            return
        frame = np.asarray(behavior.observer.rgb.get_data())
        if frame.ndim!=3 or frame.shape[-1]<3 or frame.size==0:
            return
        gate_height = gate_state = gate_actual = None
        if self.gates:
            from golf_demo_court.scripts.lift_gate import motion
            _,p,path = self.gates[0]
            height,gate_state = motion(now,p)
            gate_height = p['closed_gap_m']+height
            if behavior.moving_ball.view is not None:
                from pxr import UsdGeom
                door = behavior.stage.GetPrimAtPath(path+'/Door')
                z = UsdGeom.XformCache().GetLocalToWorldTransform(door).ExtractTranslation()[2]
                gate_actual = float(z-p['door_height_m']/2)
        name = f'frames/{len(self.frames):05d}.jpg'
        self.writes.append(self.pool.submit(encode_frame,self.folder/name,frame[:,:,:3].copy()))
        self.frames.append({'sim_s':now,'file':name,'ball_uv':self.project(ball),
                            'y':float(ball[1]),'gate_height':gate_height,
                            'gate_actual':gate_actual,'gate_state':gate_state})
        self.last_sim = now

    def finish(self, reason, now):
        if self.closed:
            return
        self.closed = True
        if self.folder is None:
            root = Path(__file__).resolve().parents[2]
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            self.folder = root/'observations/v9_runs'/f'{stamp}-failed-before-capture'/'replay'
            self.folder.mkdir(parents=True)
        data = {'reason':reason,'end_s':max(now,self.last_tick_sim),
                'wall_s':time.monotonic()-self.started,
                'gate_uv':getattr(self,'gate_pixel',None),'frames':self.frames,
                'ball_offset':getattr(self,'ball_offset',None),
                'phases':self.phases,'events':self.events,'decision':self.decision,
                'gate':self.gates[0][1] if self.gates else None}
        self.pool.submit(write_replay,self.folder,data)
        self.pool.shutdown(wait=False)
