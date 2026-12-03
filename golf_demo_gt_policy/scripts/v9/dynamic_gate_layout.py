"""Environment placement only; no gate pose or clock is exported to the policy."""
import copy
import math
import numpy as np
from golf_demo_gt_policy.scripts.v9.ball_cycle import AMPLITUDE
from golf_demo_gt_policy.scripts.v9.court_layout import model, rotation, overlap, point_distances, sample_layout


def place_gate(config, layout, rng, ball, base, bounds, ball_radius, hole_radius):
    entry = config['components']['lift_gate']
    if not entry['enabled']:
        return []
    p = entry['parameters']; local = model('lift_gate', p, ball_radius)
    occupied = []
    for item in layout['components']+layout['obstacles']+layout.get('distractors', []):
        m = model(item['name'], config['components'][item['name']]['parameters'], ball_radius)
        occupied.append(m['footprint'] @ rotation(item['yaw_rad']).T + item['translation_xy_m'])
    low, high = np.asarray(bounds); hole = np.asarray(layout['hole_xy'])
    route = np.asarray(layout['route_xy']); candidates = []
    mode = entry['placement']
    if mode in ('auto', 'route_gaps'):
        gaps = list(enumerate(layout['connections'][1:-1], 1))
        rng.shuffle(gaps)
        for index, gap in gaps:
            a, b = np.asarray(gap['from']), np.asarray(gap['to'])
            length = np.linalg.norm(b-a)
            margin = p['depth_m']/2 + .006
            if length <= 2*margin:
                continue
            for _ in range(12):
                u = rng.uniform(margin/length, 1-margin/length)
                candidates.append((a+u*(b-a), (b-a)/length, 'route_gap', index))
    if mode in ('auto', 'direct'):
        direction = (hole-ball)/np.linalg.norm(hole-ball)
        for t in rng.uniform(.15, .85, 120):
            candidates.append((ball+t*(hole-ball), direction, 'direct', None))
    for center, direction, source, gap_index in candidates:
        yaw = math.atan2(direction[1], direction[0]); rot = rotation(yaw)
        footprint = local['footprint'] @ rot.T + center
        walls = local['walls'] @ rot.T + center
        if np.any(footprint < low+.005) or np.any(footprint > high-.005):continue
        if any(overlap(footprint, other) for other in occupied):continue
        if point_distances(np.asarray(base)[None], footprint)[0] < .24:continue
        if point_distances(ball[None], footprint)[0] < ball_radius+.01:continue
        if point_distances(hole[None], footprint)[0] < hole_radius+.01:continue
        # The opening may cross the design path; fixed posts may not block it.
        if point_distances(route, walls).min() < ball_radius+.0015:continue
        return [{'id':'lift_gate', 'name':'lift_gate', 'role':'dynamic_gate',
                 'translation_xy_m':center.tolist(), 'yaw_rad':yaw,
                 'placement_source':source, 'connection_index':gap_index,
                 'entry_xy_m':(rot@local['entry']+center).tolist(),
                 'exit_xy_m':(rot@local['exit']+center).tolist(),
                 'entry_direction_xy':direction.tolist(), 'exit_direction_xy':direction.tolist(),
                 'path_xy_m':(local['path']@rot.T+center).tolist(),
                 'temporal_clearance_not_planned':True}]
    return None


def ball_lane_clear(config, layout, gates, ball, radius, bounds):
    low, high = np.asarray(bounds)
    start = np.asarray(ball)-[0.,AMPLITUDE]
    finish = np.asarray(ball)+[0.,AMPLITUDE]
    if np.any(start-radius<low) or np.any(finish+radius>high):
        raise RuntimeError('The fixed ball sweep does not fit inside the court')
    path = np.linspace(start,finish,151)
    objects = layout['components']+layout['obstacles']+layout.get('distractors',[])+gates
    for obj in objects:
        local = model(obj['name'],config['components'][obj['name']]['parameters'],radius)
        footprint = local['footprint']@rotation(obj['yaw_rad']).T+obj['translation_xy_m']
        if point_distances(path,footprint).min()<radius+.003:
            return False
    return True


def sample_ball_layout(config, rng, ball, base, bounds, hole_bounds, ball_radius, hole_radius):
    for _ in range(24):
        layout = sample_layout(config, rng, ball, base, bounds, hole_bounds, ball_radius, hole_radius)
        if ball_lane_clear(config,layout,[],ball,ball_radius,bounds):
            return layout
    raise RuntimeError('No layout fits the requested objects and moving-ball lane.')


def sample_dynamic_layout(config, rng, ball, base, bounds, hole_bounds, ball_radius, hole_radius):
    static_config = copy.deepcopy(config)
    static_config['components']['lift_gate']['enabled'] = False
    for _ in range(24):
        layout = sample_layout(static_config, rng, ball, base, bounds, hole_bounds, ball_radius, hole_radius)
        gates = place_gate(config, layout, rng, np.asarray(ball), base, bounds, ball_radius, hole_radius)
        if gates is not None and ball_lane_clear(config,layout,gates,ball,ball_radius,bounds):
            layout['dynamic_gates'] = gates
            layout['gate_timing_planned'] = False
            return layout
    raise RuntimeError('No layout fits the requested objects, gate placement and moving-ball lane.')
