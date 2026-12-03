"""Head OBB versus solids at observed geometry poses, plus unexplained observed voxels."""
import itertools
import numpy as np
from scipy.spatial import ConvexHull
from golf_demo_gt_policy.scripts.v9.court_layout import rotation

HEAD_CENTER=np.array([-.0032,.04355,.58035])
HEAD_HALF=np.array([.013,.057,.012])

def box_intersects_solid(triangles,center,orientation,margin=.0001):
    # Transform world triangles into the actual oriented head box, not its
    # larger world-axis-aligned envelope. SAT handles each triangle surface.
    tri=(triangles-center)@orientation;half=HEAD_HALF+margin
    keep=np.all(tri.max(axis=1)>=-half,axis=1)&np.all(tri.min(axis=1)<=half,axis=1)
    candidates=tri[keep]
    if len(candidates):
        edges=np.roll(candidates,-1,axis=1)-candidates
        normals=np.cross(edges[:,0],edges[:,1])
        axes=np.concatenate([normals[:,None,:],np.cross(edges[:,:,None,:],np.eye(3)[None,None,:,:]).reshape(-1,9,3)],axis=1)
        projected=np.einsum('nvc,nac->nva',candidates,axes)
        radius=np.abs(axes)@half
        if np.any(np.all((projected.min(axis=1)<=radius)&(projected.max(axis=1)>=-radius),axis=1)):
            return True
    # Surface separation also occurs when the head is wholly inside a solid.
    # A ray from the head center determines that volume-containment case.
    if not np.all((tri.min(axis=(0,1))<=0)&(tri.max(axis=(0,1))>=0)):return False
    direction=np.array([1.,.347,.223]);e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
    h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h)
    valid=np.abs(det)>1e-12
    inv=np.zeros_like(det);inv[valid]=1/det[valid]
    offset=-tri[:,0];u=inv*np.einsum('ij,ij->i',offset,h);q=np.cross(offset,e1)
    v=inv*(q@direction);distance=inv*np.einsum('ij,ij->i',e2,q)
    return bool(np.count_nonzero(valid&(u>=0)&(v>=0)&(u+v<=1)&(distance>0))%2)

class CourtSolids:
    def __init__(self,config,layout):
        from golf_demo_gt_policy.scripts.court_geometry import make_modules
        modules=make_modules({name:v['parameters'] for name,v in config['components'].items()}) if 'components' in config else {}
        self.solids={}
        for placed in layout['components']+layout.get('obstacles',[])+layout.get('distractors',[]):
            identifier=placed['id'];name=placed.get('component_type')
            if 'observed_voxels_m' in placed:
                parts=[]
                for box in placed['observed_voxels_m']:
                    center=np.array(box['center']);center[:2]-=placed['translation_xy_m']
                    points=np.array(list(itertools.product([-1,1],repeat=3)))*np.array(box['size'])/2+center
                    parts.append((points,ConvexHull(points).simplices))
            elif 'observed_collision_xy_m' in placed:
                xy = np.asarray(placed['observed_collision_xy_m']) - placed['translation_xy_m']
                height = placed['observed_box_m']['size'][2]
                points = np.column_stack((np.tile(xy, (2, 1)), np.repeat([0., height], len(xy))))
                parts = [(points, ConvexHull(points).simplices)]
            elif name in modules:
                parts=[(np.array(solid[0]),np.array(solid[1])) for _,solid,_ in modules[name]]
            elif name in ('cylinder_obstacle','cube_obstacle','rebound_barrier'):
                p=config['components'][name]['parameters']
                if name=='cylinder_obstacle':
                    angles=np.arange(64)*2*np.pi/64;r=p['radius_m']/np.cos(np.pi/64)
                    points=np.array([[r*np.cos(t),r*np.sin(t),z] for z in [0,p['height_m']] for t in angles])
                else:
                    dims=np.array([p['side_m']]*3 if name=='cube_obstacle' else [p['length_m'],p['thickness_m'],p['height_m']])
                    points=np.array(list(itertools.product([-1,1],repeat=3)))*dims/2+[0,0,dims[2]/2]
                parts=[(points,ConvexHull(points).simplices)]
            else:
                box=placed['observed_box_m'];dims=np.asarray(box['size'])
                points=np.array(list(itertools.product([-1,1],repeat=3)))*dims/2+[0,0,box['center_z']]
                parts=[(points,ConvexHull(points).simplices)]
            position=placed['geometry_pose_xy_m'] if name else placed['translation_xy_m']
            yaw = placed['geometry_pose_yaw_rad'] if name else placed['yaw_rad']
            if 'observed_collision_xy_m' in placed:
                yaw = 0.
            self.solids[identifier]=[]
            for points,faces in parts:
                points=points.copy();points[:,:2]=points[:,:2]@rotation(yaw).T+position
                self.solids[identifier].append(points[faces])

    def intersects(self,identifier,flange):
        center=flange[:3,3]+flange[:3,:3]@HEAD_CENTER
        return any(box_intersects_solid(tri,center,flange[:3,:3]) for tri in self.solids[identifier])
