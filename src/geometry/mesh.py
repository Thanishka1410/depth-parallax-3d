import numpy as np
import os
from typing import Optional, Tuple
from src.geometry.camera import PinholeCamera


class Mesh3D:
    """
    3D Surface Mesh reconstructed from a single image and depth map.
    Includes adaptive depth-discontinuity detection to avoid "rubber-sheet"
    tearing/stretching artifacts across foreground-background silhouettes.
    """
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, uvs: Optional[np.ndarray] = None):
        self.vertices = vertices.astype(np.float32)  # (V, 3)
        self.faces = faces.astype(np.int32)          # (F, 3)
        self.colors = colors                         # (V, 3)
        self.uvs = uvs                               # (V, 2)

    @classmethod
    def from_rgbd(
        cls,
        rgb: np.ndarray,
        depth: np.ndarray,
        camera: Optional[PinholeCamera] = None,
        step: int = 2,
        depth_edge_thresh: float = 0.25,
    ) -> "Mesh3D":
        """
        Creates a 3D mesh from RGB and Depth.

        Args:
            rgb: RGB image (H, W, 3)
            depth: Depth map (H, W) in meters
            camera: PinholeCamera intrinsics
            step: Pixel stride (e.g. 2 means every 2nd pixel is a vertex)
            depth_edge_thresh: Relative depth discontinuity ratio.
                If |z1 - z2| / min(z1, z2) > depth_edge_thresh, triangle is discarded.
        """
        h, w, _ = rgb.shape
        if camera is None:
            camera = PinholeCamera(width=w, height=h)

        # Downsample grid
        y_indices = np.arange(0, h, step)
        x_indices = np.arange(0, w, step)
        grid_h = len(y_indices)
        grid_w = len(x_indices)

        sub_rgb = rgb[y_indices][:, x_indices]
        sub_depth = depth[y_indices][:, x_indices]

        # Unproject vertices
        sub_cam = PinholeCamera(
            width=grid_w,
            height=grid_h,
            fx=camera.fx / step,
            fy=camera.fy / step,
            cx=camera.cx / step,
            cy=camera.cy / step,
        )
        pts_3d = sub_cam.unproject_depth(sub_depth)  # (grid_h, grid_w, 3)

        vertices = pts_3d.reshape(-1, 3)
        colors = sub_rgb.reshape(-1, 3)

        # UV coordinates [0, 1]
        u_norm = np.linspace(0.0, 1.0, grid_w)
        v_norm = np.linspace(0.0, 1.0, grid_h)
        uu, vv = np.meshgrid(u_norm, v_norm)
        uvs = np.stack([uu, 1.0 - vv], axis=-1).reshape(-1, 2)

        # Generate quad faces and split into triangles
        # Quad (i, j), (i, j+1), (i+1, j+1), (i+1, j)
        idx_grid = np.arange(grid_h * grid_w).reshape(grid_h, grid_w)
        top_left = idx_grid[:-1, :-1].reshape(-1)
        top_right = idx_grid[:-1, 1:].reshape(-1)
        bottom_left = idx_grid[1:, :-1].reshape(-1)
        bottom_right = idx_grid[1:, 1:].reshape(-1)

        # Tri 1: top_left, bottom_left, top_right
        # Tri 2: top_right, bottom_left, bottom_right
        t1 = np.stack([top_left, bottom_left, top_right], axis=-1)
        t2 = np.stack([top_right, bottom_left, bottom_right], axis=-1)
        all_faces = np.vstack([t1, t2])

        # Filter out triangles with large depth jumps (occlusion edges)
        z_vals = vertices[:, 2]
        z_a = z_vals[all_faces[:, 0]]
        z_b = z_vals[all_faces[:, 1]]
        z_c = z_vals[all_faces[:, 2]]

        z_min = np.minimum(z_a, np.minimum(z_b, z_c))
        z_max = np.maximum(z_a, np.maximum(z_b, z_c))
        rel_diff = (z_max - z_min) / np.maximum(z_min, 1e-4)

        valid_faces = all_faces[rel_diff < depth_edge_thresh]

        return cls(vertices=vertices, faces=valid_faces, colors=colors, uvs=uvs)

    def save_ply(self, filepath: str) -> None:
        """Exports 3D mesh with faces and vertex colors to PLY."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        num_v = len(self.vertices)
        num_f = len(self.faces)

        cols = self.colors
        if cols.dtype != np.uint8:
            cols = (cols * 255.0).clip(0, 255).astype(np.uint8)

        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {num_v}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element face {num_f}\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )

        with open(filepath, "w") as f:
            f.write(header)
            for v, c in zip(self.vertices, cols):
                f.write(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
            for f_idx in self.faces:
                f.write(f"3 {f_idx[0]} {f_idx[1]} {f_idx[2]}\n")

    def save_obj(self, filepath: str) -> None:
        """Exports 3D mesh to OBJ format."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        cols = self.colors
        if cols.dtype == np.uint8:
            cols = cols.astype(np.float32) / 255.0

        with open(filepath, "w") as f:
            f.write("# 3D Mesh generated by depth-parallax-3d\n")
            for v, c in zip(self.vertices, cols):
                f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n")
            if self.uvs is not None:
                for uv in self.uvs:
                    f.write(f"vt {uv[0]:.4f} {uv[1]:.4f}\n")
            # 1-indexed faces in OBJ
            for f_idx in self.faces:
                f.write(f"f {f_idx[0]+1} {f_idx[1]+1} {f_idx[2]+1}\n")
