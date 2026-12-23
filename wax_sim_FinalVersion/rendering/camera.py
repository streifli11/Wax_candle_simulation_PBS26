"""Orbit camera with OpenGL-style right-handed view and perspective projection matrices.

Pure NumPy: no windowing dependency, so it is unit tested headless.
"""
import numpy as np


class OrbitCamera:
    def __init__(self, target=(0.15, 0.06, 0.15), distance=0.55, yaw=0.7, pitch=0.35,
                 fov_deg=40.0, min_distance=0.1, max_distance=2.0):
        self.target = np.asarray(target, dtype=float)
        self.distance = float(distance)
        self.yaw = float(yaw)
        self.pitch = float(np.clip(pitch, -1.5, 1.5))
        self.fov_deg = float(fov_deg)
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)

    def eye(self):
        cp = np.cos(self.pitch)
        offset = self.distance * np.array([cp * np.sin(self.yaw),
                                           np.sin(self.pitch),
                                           cp * np.cos(self.yaw)])
        return self.target + offset

    def view_matrix(self):
        eye = self.eye()
        forward = self.target - eye
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 1.0, 0.0])
        side = np.cross(forward, up)
        side /= np.linalg.norm(side)
        true_up = np.cross(side, forward)
        m = np.eye(4)
        m[0, :3] = side
        m[1, :3] = true_up
        m[2, :3] = -forward
        m[:3, 3] = -m[:3, :3] @ eye
        return m

    def projection_matrix(self, aspect, near=0.01, far=5.0):
        f = 1.0 / np.tan(np.radians(self.fov_deg) / 2.0)
        m = np.zeros((4, 4))
        m[0, 0] = f / aspect
        m[1, 1] = f
        m[2, 2] = (far + near) / (near - far)
        m[2, 3] = 2.0 * far * near / (near - far)
        m[3, 2] = -1.0
        return m

    def rotate(self, dyaw, dpitch):
        self.yaw += dyaw
        self.pitch = float(np.clip(self.pitch + dpitch, -1.5, 1.5))

    def zoom(self, factor):
        self.distance = float(np.clip(self.distance * factor, self.min_distance, self.max_distance))
