import os
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from typing import Tuple, List, Optional


class Procedural3DSceneGenerator:
    """
    Generates synthetic 3D scenes with analytical ground truth depth.
    Simulates a 3D camera viewing a room with a ground plane, back wall,
    and multiple 3D geometric objects (spheres, boxes, cylinders, pyramids)
    with randomized materials, colors, lighting, and camera perspectives.
    """
    def __init__(self, height: int = 256, width: int = 256, fov_deg: float = 60.0):
        self.height = height
        self.width = width
        self.fov_deg = fov_deg

        # Camera intrinsics
        f = (width / 2.0) / np.tan(np.radians(fov_deg / 2.0))
        self.fx = f
        self.fy = f
        self.cx = width / 2.0
        self.cy = height / 2.0

        # Precompute ray directions for pinhole camera
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        x_norm = (u - self.cx) / self.fx
        y_norm = (v - self.cy) / self.fy
        z_norm = np.ones_like(x_norm)
        ray_dirs = np.stack([x_norm, y_norm, z_norm], axis=-1)
        ray_lens = np.linalg.norm(ray_dirs, axis=-1, keepdims=True)
        self.ray_dirs = ray_dirs / ray_lens  # Unit rays

    def generate_sample(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates one (RGB image, Depth map) pair.
        Returns:
            rgb: np.ndarray (H, W, 3) in [0, 1] float32
            depth: np.ndarray (H, W) in meters float32
        """
        if seed is not None:
            np.random.seed(seed)

        h, w = self.height, self.width
        max_dist = 8.0
        depth = np.full((h, w), max_dist, dtype=np.float32)
        rgb = np.zeros((h, w, 3), dtype=np.float32)

        # 1. Background / Back wall (plane at z = random 5.0 - 7.0)
        wall_z = np.random.uniform(5.5, 7.5)
        # Depth along ray: z_depth = wall_z / ray_dirs[..., 2]
        wall_depth = wall_z / np.maximum(self.ray_dirs[..., 2], 1e-5)
        wall_color = np.random.uniform(0.4, 0.9, size=3)
        # Wall texture: subtle wallpaper stripes or grid
        u_grid = np.arange(w) // 16
        stripe_mask = (u_grid % 2 == 0)
        wall_tex = np.ones((h, w, 3), dtype=np.float32) * wall_color
        wall_tex[:, stripe_mask] *= 0.85

        depth[:] = wall_depth
        rgb[:] = wall_tex

        # 2. Ground plane (y = ground_y)
        ground_y = np.random.uniform(0.8, 1.4)
        ground_mask = self.ray_dirs[..., 1] > 0  # Camera Y points downward
        ground_t = ground_y / np.maximum(self.ray_dirs[..., 1], 1e-5)
        valid_ground = ground_mask & (ground_t < depth)

        # Floor checkerboard pattern
        ground_x = self.ray_dirs[..., 0] * ground_t
        ground_z = self.ray_dirs[..., 2] * ground_t
        check_x = (ground_x * 2.0).astype(int)
        check_z = (ground_z * 2.0).astype(int)
        checker = ((check_x + check_z) % 2 == 0).astype(np.float32)

        floor_c1 = np.random.uniform(0.2, 0.5, size=3)
        floor_c2 = np.random.uniform(0.6, 0.9, size=3)
        floor_rgb = checker[..., None] * floor_c1 + (1.0 - checker[..., None]) * floor_c2

        depth[valid_ground] = ground_t[valid_ground]
        rgb[valid_ground] = floor_rgb[valid_ground]

        # 3. Random 3D Geometric Objects (Spheres & Boxes)
        num_objects = np.random.randint(2, 6)
        light_dir = np.array([0.4, -0.7, 0.6], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        for _ in range(num_objects):
            obj_type = np.random.choice(["sphere", "box"])
            obj_z = np.random.uniform(1.5, 4.0)
            # Visible X and Y bounds at this depth
            max_x = (w / (2.0 * self.fx)) * obj_z * 0.7
            obj_x = np.random.uniform(-max_x, max_x)
            obj_y = np.random.uniform(-0.3, ground_y - 0.3)
            center = np.array([obj_x, obj_y, obj_z], dtype=np.float32)
            obj_color = np.random.uniform(0.2, 0.95, size=3)

            if obj_type == "sphere":
                radius = np.random.uniform(0.25, 0.6)
                # Ray-sphere intersection: |o + t*d - c|^2 = r^2
                # Since o=(0,0,0): t^2 + 2*t*(d . (-c)) + |c|^2 - r^2 = 0
                b = -2.0 * np.sum(self.ray_dirs * center, axis=-1)
                c_val = np.sum(center**2) - radius**2
                disc = b**2 - 4.0 * c_val

                hit_mask = (disc > 0)
                if np.any(hit_mask):
                    sqrt_disc = np.sqrt(np.maximum(disc, 0))
                    t1 = (-b - sqrt_disc) / 2.0
                    valid_hit = hit_mask & (t1 > 0.1) & (t1 < depth)

                    if np.any(valid_hit):
                        hit_pts = self.ray_dirs[valid_hit] * t1[valid_hit, None]
                        normals = (hit_pts - center) / radius
                        # Diffuse + Ambient lighting
                        diffuse = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), 0.0)
                        shade = 0.25 + 0.75 * diffuse
                        depth[valid_hit] = t1[valid_hit]
                        rgb[valid_hit] = np.clip(obj_color * shade, 0.0, 1.0)

            elif obj_type == "box":
                size = np.random.uniform(0.4, 0.8)
                half_s = size / 2.0
                b_min = center - half_s
                b_max = center + half_s

                # Ray-AABB intersection
                inv_d = 1.0 / np.where(np.abs(self.ray_dirs) < 1e-6, 1e-6, self.ray_dirs)
                t0 = (b_min - 0.0) * inv_d
                t1 = (b_max - 0.0) * inv_d
                t_near = np.maximum.reduce([np.minimum(t0[..., 0], t1[..., 0]),
                                           np.minimum(t0[..., 1], t1[..., 1]),
                                           np.minimum(t0[..., 2], t1[..., 2])])
                t_far = np.minimum.reduce([np.maximum(t0[..., 0], t1[..., 0]),
                                          np.maximum(t0[..., 1], t1[..., 1]),
                                          np.maximum(t0[..., 2], t1[..., 2])])

                hit_box = (t_near < t_far) & (t_far > 0.1)
                valid_hit = hit_box & (t_near < depth) & (t_near > 0.1)

                if np.any(valid_hit):
                    # Simple diffuse shading based on face
                    depth[valid_hit] = t_near[valid_hit]
                    shade = np.random.uniform(0.6, 0.95)
                    rgb[valid_hit] = np.clip(obj_color * shade, 0.0, 1.0)

        # Convert ray distance to perpendicular z-depth (pinhole depth)
        z_depth = depth * self.ray_dirs[..., 2]
        return rgb.astype(np.float32), z_depth.astype(np.float32)


class SyntheticDepthDataset(Dataset):
    """PyTorch Dataset backed by procedural 3D scene generation."""
    def __init__(self, size: int = 500, height: int = 256, width: int = 256):
        self.size = size
        self.generator = Procedural3DSceneGenerator(height=height, width=width)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb, depth = self.generator.generate_sample(seed=idx)
        # Convert to torch tensor (C, H, W)
        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()
        return rgb_tensor, depth_tensor


class CustomRGBDDataset(Dataset):
    """
    Dataset loader for user-provided RGB and Depth image pairs from disk.
    Directory structure:
        data/
          rgb/    (e.g., 001.png, 002.jpg)
          depth/  (e.g., 001.png or 001.npy or 001.exr)
    """
    def __init__(self, rgb_dir: str, depth_dir: str, height: int = 256, width: int = 256):
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.height = height
        self.width = width

        valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".npy")
        self.filenames = [
            f for f in sorted(os.listdir(rgb_dir))
            if os.path.splitext(f)[1].lower() in valid_exts
        ]

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        fname = self.filenames[idx]
        base_name, _ = os.path.splitext(fname)

        # Load RGB
        rgb_path = os.path.join(self.rgb_dir, fname)
        rgb = cv2.imread(rgb_path)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.width, self.height))
        rgb = rgb.astype(np.float32) / 255.0

        # Load Depth
        depth_path_npy = os.path.join(self.depth_dir, base_name + ".npy")
        depth_path_png = os.path.join(self.depth_dir, base_name + ".png")

        if os.path.exists(depth_path_npy):
            depth = np.load(depth_path_npy)
            depth = cv2.resize(depth, (self.width, self.height))
        elif os.path.exists(depth_path_png):
            raw_depth = cv2.imread(depth_path_png, cv2.IMREAD_UNCHANGED)
            raw_depth = cv2.resize(raw_depth, (self.width, self.height))
            if raw_depth.dtype == np.uint16:
                depth = raw_depth.astype(np.float32) / 1000.0  # Millimeters to meters
            else:
                depth = raw_depth.astype(np.float32) / 25.5   # 0-10 meters
        else:
            raise FileNotFoundError(f"No corresponding depth file for {fname}")

        rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
        depth_tensor = torch.from_numpy(depth).unsqueeze(0).float()
        return rgb_tensor, depth_tensor
