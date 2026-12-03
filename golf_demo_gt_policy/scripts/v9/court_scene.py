"""Author the sampled components and their explicit local/world XY ports."""
import math
import json
from pathlib import Path
import numpy as np
from pxr import Gf,Sdf,UsdGeom,UsdPhysics,UsdShade
from golf_demo_gt_policy.scripts.court_geometry import make_modules,validate_mesh
from golf_demo_gt_policy.scripts.v9.court_layout import model,rotation,directed_ports,ARC_ENTRY_INSET_M

ROOT=Path(__file__).resolve().parents[2]


def material(stage,path,color=None,physics=None):
    mat=UsdShade.Material.Define(stage,path)
    if color is not None:
        shader=UsdShade.Shader.Define(stage,path+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.38)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    if physics is not None:
        api=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(physics['static_friction'])
        api.CreateDynamicFrictionAttr(physics['dynamic_friction'])
        api.CreateRestitutionAttr(physics['restitution'])
        prim=mat.GetPrim();prim.AddAppliedSchema('PhysxMaterialAPI')
        prim.CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('average')
        prim.CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set(physics.get('restitution_combine_mode','average'))
    return mat


def place_components(stage,layout,settings):
    stage.RemovePrim('/World/CourtComponents')
    UsdGeom.Xform.Define(stage,'/World/CourtComponents')
    placed_items=layout['components']+layout.get('obstacles',[])+layout.get('distractors',[])+layout.get('dynamic_gates',[])
    mesh_types=('arc_barrier','raised_curve','arch_bridge','wave_ramp')
    meshes=make_modules({name:entry['parameters'] for name,entry in settings['components'].items()}) if any(
        item['name'] in mesh_types for item in placed_items) else {}
    for placed in placed_items:
        name=placed['name'];entry=settings['components'][name];path='/World/CourtComponents/'+placed.get('id',name)
        if name=='lift_gate':
            from golf_demo_court.scripts.lift_gate import author_gate
            author_gate(stage,path,entry,placed['translation_xy_m'],placed['yaw_rad'])
            continue
        root=UsdGeom.Xform.Define(stage,path)
        root.AddTranslateOp().Set(Gf.Vec3d(*placed['translation_xy_m'],0.))
        root.AddRotateZOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(math.degrees(placed['yaw_rad']))
        colors={key:material(stage,path+'/Looks/'+key,color=color) for key,color in
            [('Green',(.14,.48,.12)),('Yellow',(.94,.64,.055)),('Blue',(.08,.40,.85)),('Orange',(.90,.30,.06)),('Purple',(.45,.18,.65))]}
        contact=material(stage,path+'/Looks/Contact',physics=dict(entry['physics'],
            restitution_combine_mode='max' if name=='rebound_barrier' else 'average'))
        primitive=None;p=entry['parameters']
        if name=='cylinder_obstacle':
            primitive=UsdGeom.Cylinder.Define(stage,path+'/Body');primitive.CreateRadiusAttr(p['radius_m'])
            primitive.CreateHeightAttr(p['height_m']);primitive.CreateAxisAttr('Z')
            primitive.CreateExtentAttr([(-p['radius_m'],-p['radius_m'],-p['height_m']/2),(p['radius_m'],p['radius_m'],p['height_m']/2)])
            primitive.AddTranslateOp().Set(Gf.Vec3d(0,0,p['height_m']/2));color='Orange'
        elif name in ('rebound_barrier','cube_obstacle'):
            dims=(p['side_m'],)*3 if name=='cube_obstacle' else (p['length_m'],p['thickness_m'],p['height_m'])
            primitive=UsdGeom.Cube.Define(stage,path+'/Body');primitive.CreateSizeAttr(1.)
            primitive.CreateExtentAttr([(-.5,-.5,-.5),(.5,.5,.5)])
            primitive.AddTranslateOp().Set(Gf.Vec3d(0,0,dims[2]/2));primitive.AddScaleOp().Set(Gf.Vec3f(*dims))
            color='Blue' if name=='rebound_barrier' else 'Purple'
        if primitive is not None:
            body=primitive.GetPrim();UsdPhysics.CollisionAPI.Apply(body).CreateCollisionEnabledAttr(True)
            body.AddAppliedSchema('PhysxCollisionAPI')
            body.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.0001)
            body.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
            binding=UsdShade.MaterialBindingAPI.Apply(body);binding.Bind(colors[color]);binding.Bind(contact,materialPurpose='physics')
        for part,geometry,color in meshes.get(name,[]):
            points,faces=geometry;validate_mesh(points,faces)
            mesh=UsdGeom.Mesh.Define(stage,path+'/'+part)
            mesh.CreatePointsAttr(points)
            mesh.CreateFaceVertexCountsAttr([3]*len(faces))
            mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            mesh.CreateSubdivisionSchemeAttr('none')
            array=np.asarray(points)
            mesh.CreateExtentAttr([Gf.Vec3f(*array.min(axis=0)),Gf.Vec3f(*array.max(axis=0))])
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
            binding=UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            binding.Bind(colors[color]);binding.Bind(contact,materialPurpose='physics')
        prim=root.GetPrim()
        role=placed.get('role','reflection' if name=='rebound_barrier' else 'route')
        prim.CreateAttribute('court:role',Sdf.ValueTypeNames.Token,custom=True).Set(role)
        prim.CreateAttribute('court:componentType',Sdf.ValueTypeNames.Token,custom=True).Set(name)
        prim.CreateAttribute('court:parameters',Sdf.ValueTypeNames.String,custom=True).Set(json.dumps(entry))
        if role in ('obstacle','distractor'):continue
        local=model(name,entry['parameters'],layout['ball_radius_m'])
        reverse=placed['reverse']
        pin,pout,tin,tout,_=directed_ports(local,reverse)
        port_data={'portA':local['entry'],'portB':local['exit'],
                   'portATangent':local['tin'],'portBTangent':local['tout'],
                   'entry':pin,'exit':pout,'entryTangent':tin,'exitTangent':tout}
        for key,value in port_data.items():
            prim.CreateAttribute('court:'+key+'LocalXY',Sdf.ValueTypeNames.Double2,custom=True).Set(Gf.Vec2d(*value))
        prim.CreateAttribute('court:directional',Sdf.ValueTypeNames.Bool,custom=True).Set(name=='wave_ramp')
        prim.CreateAttribute('court:reverse',Sdf.ValueTypeNames.Bool,custom=True).Set(reverse)
        if name=='arc_barrier':
            prim.CreateAttribute('court:entryInsetM',Sdf.ValueTypeNames.Double,custom=True).Set(ARC_ENTRY_INSET_M)
        prim.CreateAttribute('court:parameters',Sdf.ValueTypeNames.String,custom=True).Set(json.dumps(entry))
        if name=='rebound_barrier':
            prim.CreateAttribute('court:normalLocalXY',Sdf.ValueTypeNames.Double2,custom=True).Set(Gf.Vec2d(*local['normal']))
            prim.CreateAttribute('court:surfaceContactLocalXY',Sdf.ValueTypeNames.Double2,custom=True).Set(Gf.Vec2d(*local['surface_contact']))
    policy=stage.GetPrimAtPath('/World/GolfPolicy')
    policy.CreateAttribute('golf:layoutVersion',Sdf.ValueTypeNames.Int,custom=True).Set(3)
    policy.CreateAttribute('golf:courtLayout',Sdf.ValueTypeNames.String,custom=True).Set(json.dumps(layout))
    return layout


def write_layout_preview(layout,episode,length,width,settings,version=9):
    """A plan-view SVG shows ports, direction and the certified geometric route."""
    folder=ROOT/f'logs/v{version}/court_layouts';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'episode-{episode:04d}'
    path.with_suffix('.json').write_text(json.dumps(layout,indent=2)+'\n')
    scale=160;ox=50;oy=50+width*scale/2
    def xy(p):return f'{ox+p[0]*scale:.2f},{oy-p[1]*scale:.2f}'
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{length*scale+100}" height="{width*scale+120}" viewBox="0 0 {length*scale+100} {width*scale+120}">',
         '<rect width="100%" height="100%" fill="#eef2ed"/>',
         f'<rect x="50" y="50" width="{length*scale}" height="{width*scale}" fill="#bad5ad" stroke="#264c30"/>',
         '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#bd2637"/></marker></defs>']
    x,y=xy(layout['route_xy'][0]).split(',');a,b=xy(layout['hole_xy']).split(',')
    svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="#555" stroke-dasharray="5 4"/>')
    for index,p in enumerate(layout['components']+layout.get('obstacles',[])+layout.get('distractors',[])+layout.get('dynamic_gates',[])):
        m=model(p['name'],settings['components'][p['name']]['parameters'],layout['ball_radius_m'])
        polygons=m['footprint']@rotation(p['yaw_rad']).T+np.array(p['translation_xy_m'])
        fill={'rebound_barrier':'#2466c9','cylinder_obstacle':'#e65c18','cube_obstacle':'#783aaf'}.get(p['name'],'#719f63')
        for polygon in polygons:svg.append('<polygon points="'+' '.join(xy(point) for point in polygon)+f'" fill="{fill}" stroke="none"/>')
        center=np.mean(p['path_xy_m'],axis=0) if 'path_xy_m' in p else np.mean(polygons.reshape(-1,2),axis=0)
        label=xy(center).split(',')
        prefix='D: ' if p.get('role')=='distractor' else f'{index+1}. '
        svg.append(f'<text x="{label[0]}" y="{float(label[1])-14}" font-size="13" fill="#123420">{prefix}{p["name"]}</text>')
        for key,color in ([] if p.get('role') in ('obstacle','distractor') else [('entry_xy_m','#1469bb'),('exit_xy_m','#bd2637')]):
            a,b=xy(p[key]).split(',');svg.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
    svg.append('<polyline points="'+' '.join(xy(p) for p in layout['route_xy'])+'" fill="none" stroke="#fff5ac" stroke-width="3"/>')
    for c in layout['connections']:
        a,b=xy(c['from']).split(',');x,y=xy(c['to']).split(',')
        svg.append(f'<line x1="{a}" y1="{b}" x2="{x}" y2="{y}" stroke="#bd2637" stroke-width="2" marker-end="url(#arrow)"/>')
    for pos,color,r in [(layout['route_xy'][0],'white',layout.get('ball_radius_m',.075)),(layout['hole_xy'],'#303030',float(layout['hole_radius_m']))]:
        a,b=xy(pos).split(',');svg.append(f'<circle cx="{a}" cy="{b}" r="{r*scale}" fill="{color}" stroke="#222"/>')
    svg.append(f'<text x="50" y="{width*scale+85}" font-size="15">Geometric route only; putting policy unchanged. Blue = entry, red = exit.</text></svg>')
    path.with_suffix('.svg').write_text('\n'.join(svg))
