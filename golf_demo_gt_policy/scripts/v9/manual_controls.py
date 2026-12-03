"""Manual per-round settings; no target positions or automatic shot-power model."""
from pathlib import Path
import json


CONFIG_PATH=Path(__file__).resolve().parents[2]/'config/manual_controls.json'


def validate(config):
    if 'incoming_ball_speed_m_s' in config and not .15<=config['incoming_ball_speed_m_s']<=1.25:
        raise ValueError('Incoming ball speed must be between 0.15 and 1.25 m/s')
    if 'incoming_ball_angle_deg' in config and not 0.<=config['incoming_ball_angle_deg']<=90.:
        raise ValueError('Incoming ball angle must be between 0 and 90 degrees')
    if config['prehit_clearance_m']<=0:
        raise ValueError('prehit_clearance_m must be positive')
    if config['requested_peak_tpc_speed_m_s']<=0:
        raise ValueError('requested_peak_tpc_speed_m_s must be positive')
    if not 0<config['joint_velocity_fraction']<=1:
        raise ValueError('joint_velocity_fraction must be in (0,1]')
    for name in ['ground_static_friction','ground_dynamic_friction',
                 'ball_linear_damping_per_s','ball_angular_damping_per_s']:
        if config[name]<0:raise ValueError(name+' must be nonnegative')
    if config['ground_static_friction']<config['ground_dynamic_friction']:
        raise ValueError('ground_static_friction must be >= ground_dynamic_friction')
    return config


def settings():
    config=json.loads(CONFIG_PATH.read_text())
    if CONFIG_PATH.name=='manual_controls_v11.json':
        config.setdefault('incoming_ball_speed_m_s',.60)
        config.setdefault('incoming_ball_angle_deg',10.)
    return validate(config)


def save_settings(config):
    validate(config)
    CONFIG_PATH.write_text(json.dumps(config,indent=2)+'\n')
    return config


def apply(stage):
    from pxr import Sdf,UsdShade,UsdPhysics,PhysxSchema
    config=settings()
    material=UsdShade.Material.Define(stage,'/World/GolfGroundPhysicsMaterial')
    physics=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(config['ground_static_friction'])
    physics.CreateDynamicFrictionAttr(config['ground_dynamic_friction'])
    physics.CreateRestitutionAttr(0.)
    physx=PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx.CreateFrictionCombineModeAttr('average')
    physx.CreateRestitutionCombineModeAttr('average')
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/RandomGreen')).Bind(
        material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
    ball=stage.GetPrimAtPath('/World/Sphere')
    body=PhysxSchema.PhysxRigidBodyAPI.Apply(ball)
    body.CreateLinearDampingAttr(config['ball_linear_damping_per_s'])
    body.CreateAngularDampingAttr(config['ball_angular_damping_per_s'])
    policy=stage.GetPrimAtPath('/World/GolfPolicy')
    policy.RemoveProperty('golf:ballInitialSpeed')
    policy.CreateAttribute('golf:prehitClearance',Sdf.ValueTypeNames.Double,custom=True).Set(config['prehit_clearance_m'])
    policy.CreateAttribute('golf:strokeSpeed',Sdf.ValueTypeNames.Double,custom=True).Set(config['requested_peak_tpc_speed_m_s'])
    policy.CreateAttribute('golf:manualControls',Sdf.ValueTypeNames.String,custom=True).Set(json.dumps(config))
    # The original ball material remains 0/0, with the original restitution.
    config=dict(config,friction_combine_mode='average',ball_static_friction=0.,ball_dynamic_friction=0.,
        effective_ball_ground_static_friction=config['ground_static_friction']/2,
        effective_ball_ground_dynamic_friction=config['ground_dynamic_friction']/2)
    print('[GolfControls] APPLIED '+json.dumps(config),flush=True)
    return config
