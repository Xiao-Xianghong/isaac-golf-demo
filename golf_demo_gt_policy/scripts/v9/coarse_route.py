"""Loose observed-port graph. Fine measurement is deferred to its first entry."""
import heapq,math
import numpy as np
from golf_demo_gt_policy.scripts.v9.court_layout import point_distances


def routes(ball,hole,objects,radius,short_gate_connectors=False, *, short_observed_connectors=False):
    ball=np.asarray(ball)[:2];hole=np.asarray(hole)[:2]
    occupied=[(o['id'],np.asarray(o['footprint_xy_m'])) for o in objects]
    nodes=[dict(t,object_id=o['id'],name=o['name']) for o in objects for t in o['traversals']]
    gate_ids={o['id'] for o in objects if o['name']=='lift_gate'}
    def connector(a,b,tout=None,tin=None,source=None,target=None):
        a=np.asarray(a);b=np.asarray(b);delta=b-a;length=np.linalg.norm(delta)
        if length<.001:return None
        direction=delta/length
        short_gap = (length < 2*radius and tout is not None and tin is not None
                     and (short_observed_connectors or
                          (short_gate_connectors and (source in gate_ids or target in gate_ids))))
        for t in [tout,tin]:
            if t is None:continue
            if short_gap:
                # A few mm of lateral measurement error makes the angle of a
                # very short gap unstable. Compare the port tangents below.
                if np.dot(t,delta)<=0. or abs(np.cross(delta,t))>.010:return None
            elif np.dot(t,direction)<math.cos(math.radians(35)):return None
            if tout is not None and tin is not None and abs(np.cross(delta,t))>.030:return None
        if tout is not None and tin is not None and np.dot(tout,tin)<math.cos(math.radians(25)):return None
        for identifier,poly in occupied:
            start=2*radius+.006 if identifier==source else 0.
            end=length-(2*radius+.006 if identifier==target else 0.)
            if end<=start:continue
            samples=a+np.linspace(start,end,max(2,int((end-start)/.005)+1))[:,None]*direction
            if point_distances(samples,poly).min()<radius: return None
        return float(length)
    queue=[(0.,0,-1,(),())];serial=0;yielded=0;expanded=0
    while queue and expanded<2000:
        cost,_,index,used,path=heapq.heappop(queue);expanded+=1
        if index==-2:
            chosen=[nodes[j] for j in path]
            first=np.array(chosen[0]['entry_xy_m']) if chosen else hole
            yield {'status':'OK','source':'coarse_observed_ports','components':chosen,'length_m':cost,
                   'aim':{'kind':'first_component_entry' if chosen else 'hole','target_world_m':[*first,0.],
                          'direction_world':[*((first-ball)/np.linalg.norm(first-ball)),0.],
                          'distance_m':float(np.linalg.norm(first-ball)),
                          'first_component':chosen[0]['object_id'] if chosen else None},
                   'alignment_lateral_tolerance_m':.030,'port_tangent_tolerance_deg':25.,'gate_timing_planned':False}
            yielded+=1
            if yielded>=8:return
            continue
        if index<0:exit_point=ball;tout=None;source=None
        else:
            current=nodes[index];exit_point=current['exit_xy_m'];tout=current['exit_direction_xy'];source=current['object_id']
        finish=connector(exit_point,hole,tout,source=source)
        if finish is not None:
            serial+=1;heapq.heappush(queue,(cost+finish,serial,-2,used,path))
        for j,node in enumerate(nodes):
            if node['object_id'] in used:continue
            gap=connector(exit_point,node['entry_xy_m'],tout,node['entry_direction_xy'],source,node['object_id'])
            if gap is None:continue
            p=np.asarray(node['path_xy_m']);length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
            serial+=1;heapq.heappush(queue,(cost+gap+length,serial,j,used+(node['object_id'],),path+(j,)))
