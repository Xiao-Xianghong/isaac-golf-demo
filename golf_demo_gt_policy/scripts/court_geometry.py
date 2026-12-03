"""Parametric static solids copied from the court library; independent lane widths."""
import math
from collections import Counter

def solid(nu, nv, top, bottom):
    """Loft two parametric rectangular surfaces and close their four borders."""
    points = [f(i/nu, j/nv) for f in (top, bottom)
              for i in range(nu+1) for j in range(nv+1)]
    count = (nu+1)*(nv+1)
    faces = []
    def quad(a, b, c, d):
        faces.extend([(a, b, c), (a, c, d)])
    for i in range(nu):
        for j in range(nv):
            a = i*(nv+1)+j
            b = a+nv+1
            quad(a, b, b+1, a+1)
            quad(a+count, a+1+count, b+1+count, b+count)
    border = ([i*(nv+1) for i in range(nu+1)]
              + [nu*(nv+1)+j for j in range(1, nv+1)]
              + [i*(nv+1)+nv for i in range(nu-1, -1, -1)]
              + [j for j in range(nv-1, 0, -1)])
    for a, b in zip(border, border[1:]+border[:1]):
        quad(b, a, a+count, b+count)
    return points, faces


def validate_mesh(points, faces):
    edges = Counter(tuple(sorted((a, b))) for f in faces
                    for a, b in zip(f, (f[1], f[2], f[0])))
    assert all(n == 2 for n in edges.values()), 'Non-watertight solid'
    volume = 0.
    for a, b, c in faces:
        p, q, r = points[a], points[b], points[c]
        cross = (q[1]*r[2]-q[2]*r[1], q[2]*r[0]-q[0]*r[2], q[0]*r[1]-q[1]*r[0])
        volume += sum(x*y for x, y in zip(p, cross))/6
        ab = [q[k]-p[k] for k in range(3)]
        ac = [r[k]-p[k] for k in range(3)]
        area2 = sum((ab[(k+1)%3]*ac[(k+2)%3]-ab[(k+2)%3]*ac[(k+1)%3])**2 for k in range(3))
        assert area2 > 1e-18, 'Degenerate triangle'
    assert volume > 0, ('Incorrect winding', volume)
    return {'vertices': len(points), 'triangles': len(faces), 'closed_volume_m3': volume}



def make_modules(cfg):
    modules = {}
    # Arc parametrization: entry tangent +X; positive angle turns left.
    def curve(u, v, radius, angle, width, height, center_radius=None):
        theta = math.radians(angle)*u
        r = radius + width*(.5-v)
        return (r*math.sin(theta), (radius if center_radius is None else center_radius)-r*math.cos(theta), height)
    a = cfg['arc_barrier']
    modules['arc_barrier'] = [('Wall', solid(100, 1,
        lambda u,v: curve(u,v,a['radius_m'],a['angle_deg'],a['wall_thickness_m'],a['height_m']),
        lambda u,v: curve(u,v,a['radius_m'],a['angle_deg'],a['wall_thickness_m'],0)), 'Green')]
    a = cfg['raised_curve']
    rise = lambda u: a['rise_m']*math.sin(math.pi*u)**2
    parts = [('Deck', solid(100, 12,
        lambda u,v: curve(u,v,a['radius_m'],a['angle_deg'],a['lane_width_m'],rise(u)),
        lambda u,v: curve(u,v,a['radius_m'],a['angle_deg'],a['lane_width_m'],-.008)), 'Yellow')]
    for side in (-1, 1):
        radius = a['radius_m']+side*(a['lane_width_m']/2+a['rail_thickness_m']/2)
        parts.append(('OuterRail' if side == 1 else 'InnerRail', solid(100, 1,
            lambda u,v,r=radius: curve(u,v,r,a['angle_deg'],a['rail_thickness_m'],rise(u)+a['rail_height_m'],a['radius_m']),
            lambda u,v,r=radius: curve(u,v,r,a['angle_deg'],a['rail_thickness_m'],-.035,a['radius_m'])), 'Green'))
    modules['raised_curve'] = parts
    for key in ('arch_bridge', 'wave_ramp'):
        a = cfg[key]
        frequency = 1 if key == 'arch_bridge' else 2
        def height(u, a=a, frequency=frequency):
            scale = a['second_peak_height_ratio'] if frequency == 2 and u > .5 else 1.
            return a['rise_m']*scale*math.sin(frequency*math.pi*u)**2
        def xyz(u,v,z,a=a):
            return (a['length_m']*(u-.5),a['width_m']*(v-.5),z)
        # Each longitudinal strip is planar across Y. A single span describes
        # exactly the same surface, including its closed underside and borders.
        parts = [('Deck', solid(128, 1,
            lambda u,v: xyz(u,v,height(u)),
            lambda u,v: xyz(u,v,height(u)-a.get('deck_thickness_m',.04))
            if key == 'arch_bridge' else xyz(u,v,-.008)), 'Yellow')]
        for side in (-1, 1):
            parts.append(('LeftRail' if side == 1 else 'RightRail', solid(128, 1,
                lambda u,v,s=side: (a['length_m']*(u-.5),s*(a['width_m']/2+a['rail_thickness_m']/2)+a['rail_thickness_m']*(v-.5),height(u)+a['rail_height_m']),
                lambda u,v,s=side: (a['length_m']*(u-.5),s*(a['width_m']/2+a['rail_thickness_m']/2)+a['rail_thickness_m']*(v-.5),height(u)-a.get('deck_thickness_m',.008))), 'Green'))
        modules[key] = parts
    return modules
