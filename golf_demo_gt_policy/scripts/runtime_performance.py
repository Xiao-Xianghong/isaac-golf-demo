"""Remove obsolete GT render outputs from the GT scene."""
from pxr import UsdRender


def remove_legacy_render_products(stage):
    # These are persisted outputs inherited from the RGB-D development scenes.
    # Viewport/livestream products and camera prims are retained.
    legacy=[];viewports=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdRender.Product):
            name=prim.GetName()
            if name in ('GolfObservationRenderProduct','GolfObservation','Replicator') or name.startswith('camera_sensor_'):
                legacy.append(prim.GetPath())
            elif name.startswith('omni_kit_widget_viewport_'):
                viewports.append(prim.GetPath())
    for path in legacy:stage.RemovePrim(path)
    for prim in stage.Traverse():
        if prim.IsA(UsdRender.Settings):
            rel=UsdRender.Settings(prim).GetProductsRel()
            targets=rel.GetTargets()
            if any(p in legacy for p in targets):
                remaining=[p for p in targets if p not in legacy and stage.GetPrimAtPath(p)]
                rel.SetTargets(remaining or viewports)
    return [str(p) for p in legacy]
