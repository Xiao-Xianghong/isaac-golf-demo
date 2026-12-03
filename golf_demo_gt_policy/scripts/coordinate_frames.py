"""Metre-based world, optical camera and robot-base coordinate transforms.

All matrices use column vectors. T_AB maps frame B coordinates into frame A.
"""
import numpy as np


class CoordinateFrames:
    def __init__(self, calibration):
        self.K = np.asarray(calibration['K'], dtype=float)
        self.width, self.height = calibration['resolution_width_height']
        self._world_from = {
            'world': np.eye(4),
            'camera': np.asarray(calibration['T_WC_optical'], dtype=float),
            'base': np.asarray(calibration['T_WB'], dtype=float),
        }

    def matrix(self, source, target):
        """Return T_target_source for one of 'world', 'camera', 'base'."""
        return np.linalg.inv(self._world_from[target]) @ self._world_from[source]

    def transform_points(self, points, source, target):
        """Convert a point (3,) or a point array (...,3), in metres."""
        p = np.asarray(points, dtype=float)
        t = self.matrix(source, target)
        return p @ t[:3,:3].T + t[:3,3]

    def transform_pose(self, pose, source, target):
        """Convert a 4x4 pose expressed in source into a pose in target."""
        return self.matrix(source, target) @ np.asarray(pose, dtype=float)

    def project(self, camera_points):
        """Optical camera XYZ -> pixel UV; origin top-left, u right, v down."""
        p = np.asarray(camera_points, dtype=float)
        if np.any(p[...,2] <= 0):
            raise ValueError('Projection requires positive optical camera Z')
        q = p @ self.K.T
        return q[...,:2] / q[...,2,None]

    def backproject(self, pixels, depth_z):
        """Pixel UV + metric optical Z -> optical camera XYZ."""
        uv = np.asarray(pixels, dtype=float)
        rays = np.concatenate([uv, np.ones((*uv.shape[:-1],1))],axis=-1) @ np.linalg.inv(self.K).T
        return rays * np.asarray(depth_z,dtype=float)[...,None]
