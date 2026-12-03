"""Search observed oriented component ports, never environment route metadata."""
import heapq,math
import numpy as np
from golf_demo_gt_policy.scripts.v6.court_layout import point_distances

def search_route(ball,hole,objects,radius):
    ball=np.asarray(ball)[:2];hole=np.asarray(hole)[:2]
    occupied=[(o['id'],np.asarray(o['footprint_xy_m'])) for o in objects]
    nodes=[]
    for obj in objects:
        for t in obj.get('traversals',[]):nodes.append(dict(t,object_id=obj['id'],name=obj['name']))
    def clear(a,b,source=None,target=None):
        delta=b-a;length=np.linalg.norm(delta)
        if length<.001:return False
        d=delta/length
        for identifier,poly in occupied:
            lo=2*radius+.003 if identifier==source else 0.
            hi=length-(2*radius+.003 if identifier==target else 0.)
            if hi<=lo:continue
            samples=a+np.linspace(lo,hi,max(2,int((hi-lo)/.003)+1))[:,None]*d
            if point_distances(samples,poly).min()<radius+.001:return False
        return True
    def connector(a,b,tout=None,tin=None,source=None,target=None):
        a=np.asarray(a);b=np.asarray(b);delta=b-a;length=np.linalg.norm(delta)
        if length<.005:return None
        direction=delta/length
        for t in [tout,tin]:
            if t is None:continue
            t=np.asarray(t)
            if t@direction<math.cos(math.radians(18)):return None
            if abs(delta[0]*t[1]-delta[1]*t[0])>.007:return None
        if tout is not None and tin is not None and np.dot(tout,tin)<math.cos(math.radians(7)):return None
        if not clear(a,b,source,target):return None
        return float(length)
    # Shortest geometrically connected route; an object cannot be used twice.
    queue=[(0.,0,-1,(),())];serial=0;tested_edges=[]
    while queue:
        cost,_,index,used,path=heapq.heappop(queue)
        if index<0:exit_point=ball;tout=None;source=None
        else:
            current=nodes[index];exit_point=np.asarray(current['exit_xy_m']);tout=current['exit_direction_xy'];source=current['object_id']
        finish=connector(exit_point,hole,tout=tout,source=source)
        if finish is not None:
            selected=[nodes[i] for i in path]
            first=np.asarray(selected[0]['entry_xy_m']) if selected else hole
            direction=(first-ball)/np.linalg.norm(first-ball)
            return {'status':'OK','source':'observed_ports','components':selected,'length_m':cost+finish,
                'aim':{'kind':'first_component_entry' if selected else 'hole','target_world_m':[float(first[0]),float(first[1]),0.],
                    'direction_world':[float(direction[0]),float(direction[1]),0.],
                    'first_component':selected[0]['object_id'] if selected else None,
                    'distance_m':float(np.linalg.norm(first-ball))},'tested_edges':tested_edges,
                'alignment_lateral_tolerance_m':.007,'port_tangent_tolerance_deg':7.}
        for j,n in enumerate(nodes):
            if n['object_id'] in used:continue
            gap=connector(exit_point,n['entry_xy_m'],tout,n['entry_direction_xy'],source,n['object_id'])
            if gap is None:continue
            poly=np.asarray(n['path_xy_m']);inside_length=float(np.linalg.norm(np.diff(poly,axis=0),axis=1).sum())
            # Check the interior against every other observed footprint.
            if len(poly)>4:
                cumulative=np.r_[0,np.cumsum(np.linalg.norm(np.diff(poly,axis=0),axis=1))]
                interior=poly[(cumulative>2*radius+.003)&(cumulative<inside_length-2*radius-.003)]
                if len(interior) and any(identifier!=n['object_id'] and point_distances(interior,p).min()<radius for identifier,p in occupied):continue
            tested_edges.append({'from':source or 'ball','to':n['object_id'],'gap_m':gap})
            serial+=1;heapq.heappush(queue,(cost+gap+inside_length,serial,j,used+(n['object_id'],),path+(j,)))
    return {'status':'NO_ROUTE','source':'observed_ports','components':[],'tested_edges':tested_edges,
        'reason':'No collision-clear chain joins the observed ball, component ports and hole.'}
