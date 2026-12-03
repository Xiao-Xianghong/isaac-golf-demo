"""Terrain parameter window. Saves next-round settings, never drives the robot."""
from pathlib import Path
import json
import time
import weakref
from collections import deque

import omni.ui as ui
import omni.kit.app
import omni.usd
import carb.eventdispatcher
from omni.kit.menu.utils import MenuItemDescription,add_menu_items,remove_menu_items

from golf_demo_gt_policy.scripts.v9 import manual_controls
from golf_demo_gt_policy.scripts.v9 import court_controls_window


TITLE='Golf Controls'
FIELDS=[
    ('requested_peak_tpc_speed_m_s','Requested club peak speed','m/s'),
    ('ground_static_friction','Ground static friction',''),
    ('ground_dynamic_friction','Ground dynamic friction',''),
    ('ball_linear_damping_per_s','Ball linear damping',''),
    ('ball_angular_damping_per_s','Ball angular damping',''),
    ('joint_velocity_fraction','Joint speed fraction','0-1'),
    ('prehit_clearance_m','Prehit ball-surface clearance','m'),
]


class GolfControlsWindow:
    def __init__(self,behavior):
        self._behavior=weakref.ref(behavior)
        self._vision_window=None;self._vision_image=None;self._vision_choice=None;self._vision_path=None
        self._court=court_controls_window.CourtControlsWindow()
        self._reference=json.loads((Path(__file__).resolve().parents[2]/'config/reference_defaults.json').read_text())['text_vision_and_original_terrain']
        self._dirty=False;self._loading=False;self._last_update=0.;self._last_metrics=None
        self._frame_intervals=deque(maxlen=180)
        self._previous_frame=time.monotonic();self._last_performance_log=0.
        self.models={key:ui.SimpleFloatModel(value) for key,value in manual_controls.settings().items()}
        for model in self.models.values():model.add_value_changed_fn(self._edited)
        style={'*':{'font_size':16},'Label':{'color':0xFFE0E0E0},
               'Button':{'height':30},'CollapsableFrame':{'font_size':17}}
        self.window=ui.Window(TITLE,width=660,height=720,visible=True,style=style)
        with self.window.frame:
            with ui.HStack():
                ui.Spacer(width=10)
                with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                    with ui.VStack(spacing=7,height=0):
                        v4=behavior.motion_version in (4,9,10,11)
                        ui.Label('Golf shot settings - '+(f'v{behavior.motion_version} online timing' if behavior.motion_version in (10,11) else 'v9 moving ball and gate' if behavior.motion_version==9 else ('v4 wrist swing' if v4 else 'v3 straight stroke')),height=24,style={'font_size':20})
                        self.court_button=ui.Button('Court components...',clicked_fn=lambda:self._court.show(True),height=30)
                        if behavior.motion_version==9:ui.Button('Vision debug images...',clicked_fn=self.show_vision_debug,height=30)
                        ui.Label('Click Save settings, then Stop > Play. The current shot is unchanged.',height=34,word_wrap=True)
                        if 'incoming_ball_speed_m_s' in self.models:
                            self._field('incoming_ball_speed_m_s','Incoming ball launch speed','m/s')
                            self._field('incoming_ball_angle_deg','Incoming ball route angle','0-90 deg')
                        for key,label,unit in FIELDS[:3]:self._field(key,'Requested impact linear speed' if v4 and key=='requested_peak_tpc_speed_m_s' else label,unit)
                        if v4:ui.Label('2cm prehit; 45deg backswing + 90deg forward swing. Speed means club impact speed, not ball speed.',height=42,word_wrap=True)
                        self._pair_label=ui.Label('',height=28)
                        with ui.CollapsableFrame('Damping and motion settings',collapsed=True):
                            with ui.VStack(spacing=6):
                                for key,label,unit in FIELDS[3:]:self._field(key,label,unit)
                                ui.Label('Zero friction still has damping and gravity. High speeds are limited by the joints.',height=34,word_wrap=True)
                        with ui.HStack(height=32,spacing=6):
                            self.save_button=ui.Button('Save settings',clicked_fn=self.save,identifier='golf_save')
                            self.reload_button=ui.Button('Reload saved',clicked_fn=self.reload,identifier='golf_reload')
                            self.reference_button=ui.Button('Use reference values',clicked_fn=self.use_reference,identifier='golf_reference')
                        self._status=ui.Label('Saved settings loaded.',height=34,word_wrap=True)
                        with ui.CollapsableFrame('Reference - previous working versions',collapsed=False):
                            with ui.VStack(spacing=4):
                                self._reference_row('Parameter','golf_demo_gt_policy','Original Terrain')
                                for label,key in [('Requested peak (m/s)','requested_peak_tpc_speed_m_s'),
                                                  ('Ground static friction *','ground_runtime_reference_static_friction'),
                                                  ('Ground dynamic friction *','ground_runtime_reference_dynamic_friction'),
                                                  ('Ball static / dynamic',None),
                                                  ('Linear / angular damping',None)]:
                                    value=('0 / 0' if label.startswith('Ball') else '0.08 / 0.05') if key is None else f'{self._reference[key]:g}'
                                    self._reference_row(label,value,value)
                                self._reference_row('Joint speed time scaling','Not present','Not present')
                                ui.Label('* Ground friction was not explicitly set. Engine reference: 0.5; ball: 0. Average contact reference: 0.25.',height=42,word_wrap=True,style={'color':0xFF87C9F5})
                                ui.Label('text_vision: repeated flat-ground successes. Original Terrain: holed at 0cm; short at 10/20cm with the same speed. Current joint speed limiting stays enabled.',height=46,word_wrap=True)
                        with ui.CollapsableFrame('Runtime - read only',collapsed=False):
                            with ui.VStack(spacing=5):
                                self._runtime=ui.Label('Waiting for Play.',height=165,word_wrap=True)
                                self._applied=ui.Label('',height=45,word_wrap=True)
                        ui.Label('Saved in '+manual_controls.CONFIG_PATH.name+'. Click Reload saved after external file edits.',height=40,word_wrap=True)
                ui.Spacer(width=10)
        ui.Workspace.set_show_window_fn(TITLE,self.show)
        self._menu=[MenuItemDescription(name=TITLE,onclick_fn=lambda:self.show(True))]
        add_menu_items(self._menu,'Window')
        self._updates=omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._update,name='Golf controls window refresh')
        context=omni.usd.get_context()
        self._stage_closed=carb.eventdispatcher.get_eventdispatcher().observe_event(
            observer_name='Golf controls stage close',
            event_name=context.stage_event_name(omni.usd.StageEventType.CLOSED),
            on_event=self._on_stage_closed)
        self._update_pair();self._refresh_runtime()

    def _field(self,key,label,unit):
        with ui.HStack(height=26,spacing=6):
            ui.Label(label,width=250)
            ui.FloatField(self.models[key],width=150,precision=3,step=.01,identifier='golf_'+key)
            ui.Label(unit,width=65)

    def _reference_row(self,label,text,terrain):
        with ui.HStack(height=21,spacing=5):
            ui.Label(label,width=220)
            ui.Label(text,width=145)
            ui.Label(terrain,width=145)

    def _edited(self,model):
        if self._loading:return
        self._dirty=True
        self._status.text='Unsaved edits. Save settings to use them next round.'
        self._update_pair()

    def _update_pair(self):
        a=self.models['ground_static_friction'].as_float/2
        b=self.models['ground_dynamic_friction'].as_float/2
        self._pair_label.text=f'Draft contact friction: static {a:.3f} / dynamic {b:.3f} (average)'

    def _set_models(self,values):
        self._loading=True
        for key,model in self.models.items():model.set_value(values[key])
        self._loading=False
        self._update_pair()

    def save(self):
        values={key:round(model.as_float,6) for key,model in self.models.items()}
        try:manual_controls.save_settings(values)
        except (ValueError,OSError) as exc:
            self._status.text='Not saved: '+str(exc)
            self._status.style={'color':0xFF8080FF}
            return False
        self._dirty=False
        self._status.text='Saved for the next Stop > Play. Current shot unchanged.'
        self._status.style={'color':0xFF9AD99A}
        return True

    def reload(self):
        try:values=manual_controls.settings()
        except (ValueError,OSError) as exc:
            self._status.text='Reload failed: '+str(exc)
            return False
        self._set_models(values);self._dirty=False
        self._status.text='Saved file reloaded.'
        return True

    def use_reference(self):
        r=self._reference
        v4=self._behavior().motion_version in (4,9,10,11)
        values={'requested_peak_tpc_speed_m_s':1.5 if v4 else r['requested_peak_tpc_speed_m_s'],
            'ground_static_friction':r['ground_runtime_reference_static_friction'],
            'ground_dynamic_friction':r['ground_runtime_reference_dynamic_friction'],
            'ball_linear_damping_per_s':r['ball_linear_damping_per_s'],
            'ball_angular_damping_per_s':r['ball_angular_damping_per_s'],
            'joint_velocity_fraction':.9,'prehit_clearance_m':.02 if v4 else .15}
        if 'incoming_ball_speed_m_s' in self.models:
            values['incoming_ball_speed_m_s']=self.models['incoming_ball_speed_m_s'].as_float
            values['incoming_ball_angle_deg']=self.models['incoming_ball_angle_deg'].as_float
        self._set_models(values);self._dirty=True
        self._status.text='Reference loaded with 90% joint limit. Click Save settings to apply next round.'

    def _update(self,event):
        now=time.monotonic()
        self._frame_intervals.append(now-self._previous_frame);self._previous_frame=now
        if now-self._last_performance_log>=10 and len(self._frame_intervals)>20:
            self._last_performance_log=now
            print('[GolfPerformance] app_update_fps='+str(round(len(self._frame_intervals)/sum(self._frame_intervals),1)),flush=True)
        if now-self._last_update<.25:return
        self._last_update=now
        self._refresh_runtime()

    def _refresh_runtime(self):
        behavior=self._behavior()
        if behavior is None:return
        controller=behavior.controller
        if controller is not None and controller.planned:
            self._last_metrics={'request':controller.stroke_speed,'planned':controller.planned_peak_tpc_speed,
                'actual':controller.max_actual_tpc_speed,'line':controller.max_strike_line_deviation,
                'ratio':controller.max_actual_joint_speed_ratio}
            if behavior.motion_version in (4,9,10,11):
                self._last_metrics.update(planned=controller.planned_impact_speed,impact=controller.measured_impact_speed,
                    driver=controller.driver+1,fixed=controller.max_non_swing_joint_motion)
        names={'idle':'Waiting for Play','request_stop':'Preparing scene','preparing':'Preparing scene','settling':'Preparing scene',
               'ready':'Preparing observation','observing':'Reading GT entry targets','running':'Executing','failed':'Paused: runtime error','restoring':'Restoring initial state'}
        if behavior.motion_version in (9,10,11):names['observing']='Online RGB-D: segmentation, pose fit and route search'
        text='State: '+names.get(behavior._state,behavior._state)
        if behavior.motion_version in (4,9,10,11) and controller is not None and not controller.planned and not behavior.error:
            seconds=0. if controller.planning_started is None else time.monotonic()-controller.planning_started
            text=f'State: Planning J5/J6 wrist trajectory ({seconds:.1f}s). Arm holds initial pose.'
        if controller is not None and controller.result is not None:
            text='State: Shot completed. Stop > Play for the next round.'
        elif controller is not None and controller.planned and not behavior.error:
            text='State: '+controller.phase
            if getattr(controller,'timing_status',''):
                text+='\n'+controller.timing_status
        if behavior.motion_version in (4,9,10,11) and controller is not None and not controller.planned and behavior.error:
            text='State: Paused: wrist planning failed. Details below.'
        if behavior.motion_version==9 and behavior.observer is not None and behavior.observer.phase=='inference':
            text=f'State: Online RGB-D observation ({time.monotonic()-behavior.observer.inference_started:.1f}s). Physics paused.'
        if behavior.motion_version in (9,10,11) and behavior.observer is not None:
            text+='\nVision models: '+('ready (reused across rounds)' if behavior.observer.worker.ready else 'loading once for this scene')
        if self._frame_intervals:
            text+=f'\nScene update rate: {len(self._frame_intervals)/sum(self._frame_intervals):.1f} fps'
        if behavior.error:text+='\n'+behavior.error
        evaluator=behavior.evaluator if hasattr(behavior,'evaluator') else None
        if evaluator is not None and evaluator.entry_measurements:
            m=evaluator.entry_measurements[-1]
            text+=f"\nEntry {m['component']}: {m['speed_m_s']:.3f} m/s; ideal energy height <= {m['ideal_total_energy_height_upper_bound_m']*1000:.1f} mm"
        if self._last_metrics is not None:
            m=self._last_metrics
            error_label='plane error' if behavior.motion_version in (4,9,10,11) else 'line error'
            text+=f"\nLatest shot: requested {m['request']:.3f} > planned {m['planned']:.3f} m/s\nMeasured peak {m['actual']:.3f} m/s; {error_label} {m['line']*1000:.2f} mm\nActual joint speed ratio: {m['ratio']:.3f}"
            if behavior.motion_version in (4,9,10,11):
                impact='pending' if m['impact'] is None else f"{m['impact']:.3f} m/s"
                text+=f"\nDriver J{m['driver']}; impact estimate {impact}; other-joint drift {m['fixed']*180/3.14159265:.2f} deg"
        else:text+='\nPlanned and measured speeds appear after motion starts.'
        self._runtime.text=text
        if behavior.motion_version==9:self._refresh_vision_image()
        attr=behavior.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:manualControls')
        if attr and attr.Get():
            c=json.loads(attr.Get())
            self._applied.text=f"Applied to scene: requested {c['requested_peak_tpc_speed_m_s']:.3f} m/s; ground static / dynamic {c['ground_static_friction']:.3f} / {c['ground_dynamic_friction']:.3f}"

    def show_vision_debug(self):
        if self._vision_window is None:
            self._vision_window=ui.Window('Golf Vision Debug',width=1100,height=660)
            with self._vision_window.frame:
                with ui.VStack(spacing=8):
                    self._vision_choice=ui.ComboBox(0,'Route crop','World XY map','Object masks','Observed centers / directions','Ports','Text detections','First entrance detail','First entrance overlay')
                    self._vision_choice.model.add_item_changed_fn(lambda model,item:self._refresh_vision_image())
                    self._vision_image=ui.Image('',fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT,height=520)
                    self._vision_path=ui.Label('Waiting for online observation.',height=70,word_wrap=True)
        self._vision_window.visible=True;self._refresh_vision_image()

    def _refresh_vision_image(self):
        if self._vision_window is None:return
        behavior=self._behavior();observer=behavior.observer if behavior is not None else None
        if observer is None or not hasattr(observer,'output'):return
        names=['route_crop.png','world_xy_debug.png','segmentation_overlay.png','poses_overlay.png','ports_overlay.png','text_detection_overlay.png','first_entry_detail.png','first_entry_overlay.png']
        selected=self._vision_choice.model.get_item_value_model().as_int
        path=observer.output/names[selected]
        self._vision_path.text=str(path)
        if path.exists():
            if self._vision_image.source_url!=str(path):self._vision_image.source_url=str(path)
        elif self._vision_image.source_url:self._vision_image.source_url=''

    def show(self,visible=True):
        self.window.visible=visible
        if visible:self.window.focus()

    def _on_stage_closed(self,event):
        # This Kit version delays BehaviorScript destruction until the next
        # stage opens. Release the scene-owned UI as soon as this stage closes.
        behavior=self._behavior()
        if behavior is not None and behavior._panel is self:behavior._panel=None
        self.destroy()

    def destroy(self):
        if self._vision_window is not None:
            self._vision_window.visible=False;self._vision_window.destroy();self._vision_window=None
        if self._court is not None:
            self._court.destroy();self._court=None
        self._updates=None
        self._stage_closed=None
        remove_menu_items(self._menu,'Window')
        ui.Workspace.set_show_window_fn(TITLE,None)
        self.window.visible=False
        self.window.destroy()
        self.window=None
        self._menu=[]
