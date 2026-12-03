"""Native Isaac UI for obstacle selection and dimensions, ahead of layout integration."""
import omni.ui as ui
from omni.kit.menu.utils import MenuItemDescription,add_menu_items,remove_menu_items
from golf_demo_gt_policy.scripts.v9 import court_settings

TITLE='Golf Court Components'


class CourtControlsWindow:
    def __init__(self):
        self._loading=True
        self._saved=court_settings.settings()
        self.enabled={};self.models={};self._derived={};self.sections={}
        self.distractor_enabled={};self.distractor_count={}
        for name,entry in self._saved['components'].items():
            self.enabled[name]=ui.SimpleBoolModel(entry['enabled'])
            self.models[name]={group:{key:ui.SimpleFloatModel(value) for key,value in entry[group].items()}
                for group in ('parameters','physics')}
            if name in court_settings.DISTRACTOR_TYPES:
                d=entry['distractors'];self.distractor_enabled[name]=ui.SimpleBoolModel(d['enabled'])
                self.distractor_count[name]=ui.SimpleIntModel(d['count'])
        self.window=ui.Window(TITLE,width=650,height=790,visible=True,
            position_x=700,position_y=70,style={'*':{'font_size':16}})
        with self.window.frame:
            with ui.HStack():
                ui.Spacer(width=12)
                with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                    with ui.VStack(spacing=8,height=0):
                        ui.Label('Court components',height=28,style={'font_size':21})
                        ui.Label('Each checked item appears once. Routes: four original modules + 45-degree rebound. Obstacles: cylinder/cube centers on the ball-hole segment. No overlaps or blocked design route.',height=80,word_wrap=True)
                        ui.Label('Distractor copies are independent of Include. They use the same dimensions/material and stay clear of both the direct line and the correct route.',height=52,word_wrap=True)
                        ui.Label(f"Reference ball diameter: {self._saved['reference_ball_diameter_m']*1000:.2f} mm. Lane widths are configured independently below.",height=36,word_wrap=True)
                        self._selection=ui.Label('',height=55,word_wrap=True)
                        for name in self.enabled:
                            label,fields=court_settings.COMPONENTS[name]
                            with ui.HStack(height=30):
                                ui.CheckBox(self.enabled[name],width=24,identifier='court_enable_'+name)
                                ui.Label('Include '+label)
                            if name in court_settings.DISTRACTOR_TYPES:
                                with ui.HStack(height=28):
                                    ui.CheckBox(self.distractor_enabled[name],width=24,identifier='court_distractor_enable_'+name)
                                    ui.Label('Also add as distractor',width=245)
                                    ui.Label('Count',width=55)
                                    ui.IntField(self.distractor_count[name],width=90,identifier='court_distractor_count_'+name)
                            self.sections[name]=ui.CollapsableFrame(label+' parameters',collapsed=True)
                            with self.sections[name]:
                                with ui.VStack(spacing=5,height=0):
                                    if name=='lift_gate':
                                        ui.Label('One physical lift gate. No sill. Shot timing is unchanged; passing depends on the opening window.',height=50,word_wrap=True)
                                        self.gate_placement=ui.ComboBox(['auto','direct','route_gaps'].index(self._saved['components'][name]['placement']),
                                            'Auto: route gap, otherwise direct line','Direct ball-hole segment','Between route components')
                                        self.gate_placement.model.add_item_changed_fn(lambda *_:self._edited(None))
                                    for key,caption,unit in fields:self._field(name,'parameters',key,caption,unit)
                                    self._derived[name]=ui.Label('',height=30,word_wrap=True)
                                    with ui.CollapsableFrame('Contact material',collapsed=True):
                                        with ui.VStack(spacing=5,height=0):
                                            for key,caption,unit in court_settings.PHYSICS:self._field(name,'physics',key,caption,unit)
                        with ui.HStack(height=34,spacing=6):
                            self.save_button=ui.Button('Save component settings',clicked_fn=self.save,identifier='court_save')
                            self.reload_button=ui.Button('Reload saved',clicked_fn=self.reload,identifier='court_reload')
                            self.defaults_button=ui.Button('Compact defaults',clicked_fn=self.restore_defaults,identifier='court_defaults')
                        self._status=ui.Label('Saved configuration loaded. Apply with Stop > Play.',height=50,word_wrap=True)
                        ui.Label('Saved to '+court_settings.CONFIG_PATH.name+'. These settings are independent of shot speed and ground friction.',height=45,word_wrap=True)
                ui.Spacer(width=12)
        for model in self.enabled.values():model.add_value_changed_fn(self._edited)
        for model in list(self.distractor_enabled.values())+list(self.distractor_count.values()):model.add_value_changed_fn(self._edited)
        for groups in self.models.values():
            for values in groups.values():
                for model in values.values():model.add_value_changed_fn(self._edited)
        self._loading=False;self._refresh()
        ui.Workspace.set_show_window_fn(TITLE,self.show)
        self._menu=[MenuItemDescription(name=TITLE,onclick_fn=lambda:self.show(True))]
        add_menu_items(self._menu,'Window')

    def _field(self,name,group,key,caption,unit):
        with ui.HStack(height=27,spacing=5):
            ui.Label(caption,width=265)
            ui.FloatField(self.models[name][group][key],width=140,precision=6 if unit=='m' else 3,step=.001 if unit=='m' else .01,
                identifier='court_'+name+'_'+key)
            ui.Label(unit,width=55)

    def _edited(self,model):
        if self._loading:return
        self._status.text='Unsaved component edits. Click Save component settings.'
        self._refresh()

    def _refresh(self):
        selected=[court_settings.COMPONENTS[name][0] for name,enabled in self.enabled.items() if enabled.as_bool]
        total=sum(self.distractor_count[n].as_int for n in self.distractor_enabled if self.distractor_enabled[n].as_bool)
        self._selection.text='Selected: '+(', '.join(selected) if selected else 'none')+f'; distractors: {total}'
        for name,label in self._derived.items():
            p=self.models[name]['parameters']
            if name=='wave_ramp':
                label.text=f"Second peak: {p['rise_m'].as_float*p['second_peak_height_ratio'].as_float:.4f} m; direction +X."
            elif name=='lift_gate':
                period=p['period_s'].as_float
                label.text=f"Open hold: {period*p['open_fraction'].as_float:.2f}s; raised bottom: {p['closed_gap_m'].as_float+p['lift_m'].as_float:.3f}m."
            elif name=='arch_bridge':
                label.text=f"Center under-deck clearance: {p['rise_m'].as_float-p['deck_thickness_m'].as_float:.3f} m."
            elif name=='raised_curve':
                label.text=f"Clear lane / ball diameter: {p['lane_width_m'].as_float/self._saved['reference_ball_diameter_m']:.2f}."
            elif name=='rebound_barrier':
                label.text='Route node: 45-degree incidence / reflection; material uses max restitution combine.'
            elif name in ('cylinder_obstacle','cube_obstacle'):
                label.text='Obstacle only. Center lies on the ball-hole segment; route must bypass it.'
            else:label.text='Static curved collision wall.'

    def _set(self,config):
        self._loading=True
        for name,entry in config['components'].items():
            self.enabled[name].set_value(entry['enabled'])
            if name=='lift_gate':self.gate_placement.model.get_item_value_model().set_value(['auto','direct','route_gaps'].index(entry['placement']))
            if name in self.distractor_enabled:
                self.distractor_enabled[name].set_value(entry['distractors']['enabled'])
                self.distractor_count[name].set_value(entry['distractors']['count'])
            for group,models in self.models[name].items():
                for key,model in models.items():model.set_value(entry[group][key])
        self._loading=False;self._refresh()

    def save(self):
        config={'reference_ball_diameter_m':self._saved['reference_ball_diameter_m'],'components':{}}
        for name,groups in self.models.items():
            config['components'][name]={'enabled':self.enabled[name].as_bool,
                **{group:{key:round(model.as_float,6) for key,model in models.items()} for group,models in groups.items()}}
            if name=='lift_gate':config['components'][name]['placement']=['auto','direct','route_gaps'][self.gate_placement.model.get_item_value_model().as_int]
            if name in self.distractor_enabled:
                config['components'][name]['distractors']={'enabled':self.distractor_enabled[name].as_bool,
                    'count':self.distractor_count[name].as_int}
        try:court_settings.save_settings(config)
        except (ValueError,OSError) as exc:
            self._status.text='Not saved: '+str(exc)
            return False
        self._saved=config
        self._status.text='Saved for the next Stop > Play. The current layout is unchanged.'
        return True

    def reload(self):
        try:config=court_settings.settings()
        except (ValueError,OSError) as exc:
            self._status.text='Reload failed: '+str(exc)
            return False
        self._saved=config;self._set(config)
        self._status.text='Saved component configuration reloaded.'
        return True

    def restore_defaults(self):
        self._set(court_settings.defaults(self.enabled))
        self._status.text='Compact defaults loaded; all unchecked. Click Save to keep them.'

    def show(self,visible=True):
        self.window.visible=visible
        if visible:self.window.focus()

    def destroy(self):
        remove_menu_items(self._menu,'Window')
        ui.Workspace.set_show_window_fn(TITLE,None)
        self._menu=[]
        self.window.visible=False;self.window.destroy();self.window=None
