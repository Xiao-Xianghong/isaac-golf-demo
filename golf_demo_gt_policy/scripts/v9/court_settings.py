"""V3 route, obstacle and independent same-type distractor settings."""
from pathlib import Path
import json
import math

ROOT=Path(__file__).resolve().parents[2]
CONFIG_PATH=ROOT/'config/court_components.json'
LIBRARY_CONFIG=ROOT.parent/'golf_demo_court/config/components.json'

# name: (display name, [(parameter, label, unit), ...])
COMPONENTS={
    'lift_gate':('Lift gate - periodic opening',[
        ('width_m','Clear opening width','m'),('depth_m','Frame depth','m'),
        ('post_thickness_m','Post / beam thickness','m'),('clear_height_m','Height below top beam','m'),
        ('door_height_m','Door leaf height','m'),('door_thickness_m','Door leaf thickness','m'),
        ('closed_gap_m','Closed bottom gap','m'),('lift_m','Vertical lift','m'),
        ('period_s','Full cycle period','s'),('open_fraction','Open hold / period','ratio'),
        ('closed_fraction','Closed hold / period','ratio'),('phase_offset_s','Phase offset','s'),
        ('door_mass_kg','Door mass','kg'),('drive_stiffness','Drive stiffness','N/m'),
        ('drive_damping','Drive damping','Ns/m'),('max_force_n','Drive force limit','N')]),
    'arc_barrier':('Arc barrier',[
        ('radius_m','Arc center radius','m'),('angle_deg','Arc angle','deg'),
        ('wall_thickness_m','Wall thickness','m'),('height_m','Wall height','m')]),
    'raised_curve':('Raised curve',[
        ('radius_m','Lane center radius','m'),('angle_deg','Turn angle','deg'),
        ('lane_width_m','Clear lane width','m'),('rise_m','Peak height','m'),
        ('rail_height_m','Rail height above deck','m'),('rail_thickness_m','Rail thickness','m')]),
    'arch_bridge':('Arch bridge',[
        ('length_m','Length','m'),('width_m','Clear lane width','m'),
        ('rise_m','Peak height','m'),('deck_thickness_m','Deck thickness','m'),
        ('rail_height_m','Rail height above deck','m'),('rail_thickness_m','Rail thickness','m')]),
    'wave_ramp':('Wave ramp',[
        ('length_m','Length','m'),('width_m','Clear lane width','m'),
        ('rise_m','First peak height','m'),('second_peak_height_ratio','Second / first peak','ratio'),
        ('rail_height_m','Rail height above deck','m'),('rail_thickness_m','Rail thickness','m')]),
    'rebound_barrier':('Rebound barrier - route',[
        ('length_m','Length','m'),('thickness_m','Thickness','m'),('height_m','Height','m')]),
    'cylinder_obstacle':('Cylinder - obstacle',[
        ('radius_m','Radius','m'),('height_m','Height','m')]),
    'cube_obstacle':('Cube - obstacle',[
        ('side_m','Side length','m')]),
}
PHYSICS=[('static_friction','Static friction',''),('dynamic_friction','Dynamic friction',''),
         ('restitution','Restitution','0-1')]
DISTRACTOR_TYPES=('arc_barrier','raised_curve','arch_bridge','wave_ramp','rebound_barrier')


def defaults(component_names=None):
    result=json.loads((ROOT/'config/court_component_defaults_v9.json').read_text())
    if component_names is not None:
        result['components'] = {name:result['components'][name] for name in component_names}
    for name,entry in result['components'].items():
        entry['enabled']=False
        if name in DISTRACTOR_TYPES:entry['distractors']['enabled']=False
    return result


def validate(config):
    diameter=config['reference_ball_diameter_m']
    if not math.isfinite(diameter) or diameter<=0:raise ValueError('Reference ball diameter must be positive')
    for name,(label,fields) in COMPONENTS.items():
        if name=='lift_gate' and name not in config['components']:continue
        entry=config['components'][name]
        if not isinstance(entry['enabled'],bool):raise ValueError(label+': enabled must be a checkbox value')
        if name in DISTRACTOR_TYPES:
            d=entry['distractors']
            if not isinstance(d['enabled'],bool) or type(d['count']) is not int or d['count']<0:
                raise ValueError(label+': distractor count must be a nonnegative integer')
            if d['enabled'] and d['count']==0:raise ValueError(label+': choose at least one distractor or uncheck it')
        params=entry['parameters']
        if name=='lift_gate':
            from golf_demo_court.scripts.lift_gate import validate as validate_gate
            validate_gate(params, diameter)
            if entry['placement'] not in ('auto','direct','route_gaps'):
                raise ValueError('Lift gate placement must be auto, direct or route_gaps')
        for key,caption,_ in fields:
            value=params[key]
            if not math.isfinite(value):raise ValueError(label+': '+caption+' must be finite')
            if name=='lift_gate':continue
            nonnegative=key in ('rise_m','second_peak_height_ratio')
            if value<0 or (not nonnegative and value==0):
                raise ValueError(label+': '+caption+(' must be nonnegative' if nonnegative else ' must be positive'))
        if 'angle_deg' in params and params['angle_deg']>=360:
            raise ValueError(label+': angle must be less than 360 degrees')
        if name=='arc_barrier' and params['radius_m']<=params['wall_thickness_m']/2:
            raise ValueError(label+': radius must exceed half the wall thickness')
        if name=='raised_curve' and params['radius_m']<=params['lane_width_m']/2+params['rail_thickness_m']:
            raise ValueError(label+': radius is too small for the lane and inner rail')
        physics=entry['physics']
        for key,caption,_ in PHYSICS:
            if not math.isfinite(physics[key]) or physics[key]<0:
                raise ValueError(label+': '+caption+' must be finite and nonnegative')
        if physics['static_friction']<physics['dynamic_friction']:
            raise ValueError(label+': static friction must be >= dynamic friction')
        if physics['restitution']>1:raise ValueError(label+': restitution must be <= 1')
    if any(config['components'][n]['enabled'] for n in ('cylinder_obstacle','cube_obstacle')) and not any(
        config['components'][n]['enabled'] for n in ('arc_barrier','raised_curve','rebound_barrier')):
        raise ValueError('Direct-line obstacles require an arc, raised curve or rebound barrier to form a bypass route.')
    return config


def settings():
    return validate(json.loads(CONFIG_PATH.read_text()))


def save_settings(config):
    validate(config)
    CONFIG_PATH.write_text(json.dumps(config,indent=2)+'\n')
