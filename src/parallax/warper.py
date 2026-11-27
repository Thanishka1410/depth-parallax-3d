import numpy as np
import cv2
from typing import Tuple, Optional
from src.geometry.camera import PinholeCamera


class DepthWarper:
    """
    3D Image Warper with Z-buffer and Disocclusion Inpainting.
    Synthesizes novel camera viewpoints from a single RGB-D image:
    1. Unprojects RGB pixels to 3D points using reference camera intrinsics.
    2. Applies 3D rigid Euclidean transformation [R | t] (camera movement).
    3. Projects 3D points onto virtual camera sensor with Z-buffering.
    4. Inpaints disocclusion holes (regions revealed behind foreground objects).
    """
    def __init__(self, camera: Optional[PinholeCamera] = None):
        self.camera = camera

    def warp_view(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        tx: float = 0.0,
        ty: float = 0.0,
        tz: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        roll_deg: float = 0.0,
        inpaint_holes: bool = True,
        inpaint_radius: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Renders a novel viewpoint shifted by translation (tx, ty, tz) and rotation (pitch, yaw, roll).

        Args:
            rgb: RGB image (H, W, 3) in [0, 255] uint8 or [0, 1] float
            depth: Depth map (H, W) in meters
            tx, ty, tz: Camera translation along X (right), Y (down), Z (forward)
            pitch_deg, yaw_deg, roll_deg: Rotation angles in degrees
            inpaint_holes: Whether to seamlessly inpaint disoccluded holes

        Returns:
            warped_rgb: (H, W, 3) uint8 rendered image
            warped_depth: (H, W) float32 rendered depth map
            hole_mask: (H, W) bool mask where True indicates disoccluded holes
        """
        h, w, c = rgb.shape
        cam = self.camera if self.camera is not None else PinholeCamera(width=w, height=h)

        if rgb.dtype != np.uint8:
            rgb_uint8 = (rgb * 255.0).clip(0, 255).astype(np.uint8)
        else:
            rgb_uint8 = rgb

        # 1. Unproject reference 2D pixels to 3D world points
        pts_3d = cam.unproject_depth(depth)  # (H, W, 3)
        pts_flat = pts_3d.reshape(-1, 3)     # (N, 3)
        colors_flat = rgb_uint8.reshape(-1, 3)

        # 2. Build 3D Rotation Matrix R (Euler ZYX)
        rx = np.radians(pitch_deg)
        ry = np.radians(yaw_deg)
        rz = np.radians(roll_deg)

        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(rx), -np.sin(rx)],
            [0.0, np.sin(rx), np.cos(rx)]
        ], dtype=np.float32)

        Ry = np.array([
            [np.cos(ry), 0.0, np.sin(ry)],
            [0.0, 1.0, 0.0],
            [-np.sin(ry), 0.0, np.cos(ry)]
        ], dtype=np.float32)

        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0.0],
            [np.sin(rz), np.cos(rz), 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        R = Rz @ Ry @ Rx
        t = np.array([tx, ty, tz], dtype=np.float32)

        # Transform 3D points into virtual camera coordinate system
        # P_new = R * (P - t)
        transformed_pts = (pts_flat - t) @ R.T

        # 3. Project to virtual camera sensor
        z = transformed_pts[:, 2]
        valid_z = z > 0.05

        u = (transformed_pts[:, 0] * cam.fx / np.maximum(z, 1e-4)) + cam.cx
        v = (transformed_pts[:, 1] * cam.fy / np.maximum(z, 1e-4)) + cam.cy

        u_round = np.round(u).astype(np.int32)
        v_round = np.round(v).astype(np.int32)

        in_bounds = (u_round >= 0) & (u_round < w) & (v_round >= 0) & (v_round < h) & valid_z

        u_idx = u_round[in_bounds]
        v_idx = v_round[in_bounds]
        z_valid = z[in_bounds]
        c_valid = colors_flat[in_bounds]

        # 4. Z-Buffer Rasterization (Closer pixels overwrite farther ones)
        # Sort back-to-front so closer points are written last in buffer
        sort_order = np.argsort(-z_valid)
        u_sorted = u_idx[sort_order]
        v_sorted = v_idx[sort_order]
        z_sorted = z_valid[sort_order]
        c_sorted = c_valid[sort_order]

        out_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        out_depth = np.full((h, w), np.inf, dtype=np.float32)
        hit_count = np.zeros((h, w), dtype=np.int32)

        # Write to canvas
        out_rgb[v_sorted, u_sorted] = c_sorted
        out_depth[v_sorted, u_sorted] = z_sorted
        hit_count[v_sorted, u_sorted] = 1

        # Multi-pixel splatting to close 1-pixel sampling gaps
        kernel_splat = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        splat_mask = (hit_count == 1).astype(np.uint8)
        dilated_mask = cv2.dilate(splat_mask, kernel_splat)

        # Disocclusion hole identification
        hole_mask = (dilated_mask == 0)

        # 5. Hole Inpainting (Disocclusion handling)
        if inpaint_holes and np.any(hole_mask):
            inpaint_mask = (out_rgb.sum(axis=-1) == 0).astype(np.uint8)
            # Use Navier-Stokes or Fast Marching Telea inpainting
            out_rgb = cv2.inpaint(out_rgb, inpaint_mask, inpaint_radius, cv2.INPAINT_TELEA)

            # Inpaint depth values as well using median/morphology
            valid_depth_mask = np.isfinite(out_depth)
            if np.any(~valid_depth_mask):
                out_depth[~valid_depth_mask] = np.max(depth)

        return out_rgb, out_depth, hole_mask
