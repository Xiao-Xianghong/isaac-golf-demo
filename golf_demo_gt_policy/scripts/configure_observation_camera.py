"""Author the captured viewport pose as a fixed 1920x1080 RGB-D camera."""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom

CAMERA_PATH = '/World/GolfObservationCamera'
PRODUCT_PATH = '/Render/OmniverseKit/HydraTextures/GolfObservation'
WIDTH, HEIGHT = 1920, 1080


def configure_camera(stage):
    source_path = Path(__file__).resolve().parents[1]/'config/camera_view_source.json'
    source = json.loads(source_path.read_text())
    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    world = Gf.Matrix4d(*[x for row in source['world_matrix_gf_row_vectors'] for x in row])
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim().GetParent())
    xf = UsdGeom.Xformable(camera)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(world*parent_world.GetInverse())
    focal = float(source['camera_attributes']['focalLength'])
    # Match the visible viewport's horizontal FOV, rather than its stale aperture.
    horizontal = 2*focal/source['projection_matrix_gf_row_vectors'][0][0]
    camera.CreateProjectionAttr('perspective')
    camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(horizontal)
    camera.CreateVerticalApertureAttr(horizontal*HEIGHT/WIDTH)
    camera.CreateHorizontalApertureOffsetAttr(0.)
    camera.CreateVerticalApertureOffsetAttr(0.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 50.))
    camera.CreateFStopAttr(0.)
    camera.GetPrim().CreateAttribute('golf:resolution', Sdf.ValueTypeNames.Int2, custom=True).Set(Gf.Vec2i(WIDTH, HEIGHT))
    return camera


def calibration(stage):
    """Column-vector optical/world/base transforms, with depth Z in metres."""
    camera = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA_PATH))
    cache = UsdGeom.XformCache()
    world_usd = np.array(cache.GetLocalToWorldTransform(camera.GetPrim())).T
    # USD camera: +X right, +Y up, -Z forward. CV: +X right, +Y down, +Z forward.
    world_optical = world_usd@np.diag([1., -1., -1., 1.])
    world_base = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/flexiv_rizon4'))).T
    f = float(camera.GetFocalLengthAttr().Get())
    ha, va = float(camera.GetHorizontalApertureAttr().Get()), float(camera.GetVerticalApertureAttr().Get())
    k = np.array([[WIDTH*f/ha, 0., WIDTH/2], [0., HEIGHT*f/va, HEIGHT/2], [0., 0., 1.]])
    return {
        'resolution_width_height': [WIDTH, HEIGHT],
        'K': k.tolist(), 'distortion_coefficients': [0.,0.,0.,0.,0.],
        'matrix_convention': 'column vectors; T_AB maps coordinates from frame B to frame A',
        'camera_optical_axes': '+X right, +Y down, +Z forward',
        'world_axes': '+X along field length, +Y across field width, +Z up',
        'world_origin_m': [0.,0.,0.],
        'robot_base_prim': '/World/flexiv_rizon4',
        'robot_model_base_frame': 'base_link',
        'T_WC_optical': world_optical.tolist(),
        'T_CW_optical': np.linalg.inv(world_optical).tolist(),
        'T_WC_usd': world_usd.tolist(),
        'T_WB': world_base.tolist(),
        'T_BW': np.linalg.inv(world_base).tolist(),
        'T_BC_optical': (np.linalg.inv(world_base)@world_optical).tolist(),
        'T_CB_optical': (np.linalg.inv(world_optical)@world_base).tolist(),
        'depth': {'annotator': 'distance_to_image_plane', 'units': 'metres',
                  'meaning': 'optical-axis Z, not Euclidean range',
                  'backprojection': 'p_C = depth_m[v,u] * inverse(K) @ [u,v,1]'},
        'camera_prim': CAMERA_PATH, 'render_product_prim': PRODUCT_PATH,
        'focal_length_usd': f, 'horizontal_aperture_usd': ha, 'vertical_aperture_usd': va,
        'position_world_m': world_optical[:3,3].tolist(),
        'horizontal_fov_degrees': float(np.degrees(2*np.arctan(ha/(2*f)))),
        'vertical_fov_degrees': float(np.degrees(2*np.arctan(va/(2*f)))),
    }
