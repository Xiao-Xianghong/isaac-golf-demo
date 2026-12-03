"""Select a planar GT aiming line; independent of Isaac and the IK solver."""
import numpy as np


def resolve_aim(ball,hole,first_entry=None,entry_direction=None,first_component=None):
    ball=np.asarray(ball,dtype=float);hole=np.asarray(hole,dtype=float)
    target=hole.copy() if first_entry is None else np.asarray(first_entry,dtype=float).copy()
    delta=target-ball;delta[2]=0.
    distance=float(np.linalg.norm(delta))
    if distance<1e-6:raise ValueError('GT aim target coincides with the ball')
    direction=delta/distance
    lateral_error=0.;angle_error=0.
    if first_entry is not None:
        tangent=np.asarray(entry_direction,dtype=float)[:2]
        tangent=tangent/np.linalg.norm(tangent)
        lateral_error=float(abs(delta[0]*tangent[1]-delta[1]*tangent[0]))
        dot=float(np.clip(direction[:2]@tangent,-1,1))
        angle_error=float(np.arccos(dot))
        if lateral_error>.002 or dot<.999:
            raise ValueError(f'Ball-to-entry GT line is not aligned with the component inlet: lateral={lateral_error:.6f} m, angle={angle_error:.6f} rad')
    return {'target_world_m':target.tolist(),'direction_world':direction.tolist(),
        'distance_m':distance,'first_component':first_component,
        'entry_direction_xy':None if entry_direction is None else list(map(float,entry_direction[:2])),
        'entry_alignment_lateral_error_m':lateral_error,'entry_alignment_angle_error_rad':angle_error,
        'kind':'hole' if first_entry is None else 'first_component_entry'}
