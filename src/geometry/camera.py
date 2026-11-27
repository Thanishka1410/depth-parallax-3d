import numpy as np
from typing import Tuple, Optional


class PinholeCamera:
    """
    Pinhole Camera model for 2D <-> 3D unprojection and projection.
    Coordinates convention:
    - X: right
    - Y: down
    - Z: forward (optical axis, depth)
    """
    def __init__(
        self,
        width: int,
        height: int,
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        fov_deg: float = 60.0,
    ):
        self.width = width
        self.height = height

        # If focal lengths are not explicitly provided, derive from field of view
        if fx is None or fy is None:
            f = (width / 2.0) / np.tan(np.radians(fov_deg / 2.0))
            self.fx = f if fx is None else fx
            self.fy = f if fy is None else fy
        else:
            self.fx = fx
            self.fy = fy

        self.cx = width / 2.0 if cx is None else cx
        self.cy = height / 2.0 if cy is None else cy

    @property
    def K(self) -> np.ndarray:
        """3x3 Intrinsic camera calibration matrix."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    def unproject_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Unprojects a 2D depth map (H, W) into a 3D point cloud grid (H, W, 3).
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth
        """
        h, w = depth_map.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        z = depth_map.astype(np.float32)
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy

        pts_3d = np.stack([x, y, z], axis=-1)
        return pts_3d

    def project_points(self, points_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Projects 3D points (N, 3) to 2D image coordinates (N, 2) and depth (N,).
        """
        z = points_3d[:, 2]
        valid_mask = z > 1e-4

        u = (points_3d[:, 0] * self.fx / np.maximum(z, 1e-4)) + self.cx
        v = (points_3d[:, 1] * self.fy / np.maximum(z, 1e-4)) + self.cy

        coords_2d = np.stack([u, v], axis=-1)
        return coords_2d, valid_mask
