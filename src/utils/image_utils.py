import numpy as np
import cv2
from PIL import Image
from typing import Union, Tuple, Optional
import os


def load_image(image_input: Union[str, np.ndarray, Image.Image], target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Loads an image into a uint8 RGB numpy array (H, W, 3).
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image file not found: {image_input}")
        bgr = cv2.imread(image_input)
        if bgr is None:
            raise ValueError(f"Failed to read image at {image_input}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        if image_input.dtype != np.uint8:
            if image_input.max() <= 1.0:
                rgb = (image_input * 255.0).clip(0, 255).astype(np.uint8)
            else:
                rgb = image_input.clip(0, 255).astype(np.uint8)
        else:
            rgb = image_input.copy()
        if len(rgb.shape) == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    if target_size is not None:
        rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)

    return rgb


def depth_to_colormap(
    depth: np.ndarray,
    colormap: str = "inferno",
    invert: bool = True,
    percentile_norm: bool = True,
) -> np.ndarray:
    """
    Converts a 2D float depth map to an RGB colormap image for visualization.

    Args:
        depth: (H, W) float32 depth map
        colormap: 'inferno', 'magma', 'viridis', 'plasma', 'turbo'
        invert: Invert colormap so near is bright / warm, far is dark / cool
        percentile_norm: Clip outliers at 1st and 99th percentiles for robust contrast

    Returns:
        colored_depth: (H, W, 3) uint8 RGB image
    """
    d = depth.copy().astype(np.float32)
    valid_mask = np.isfinite(d) & (d > 0)

    if not np.any(valid_mask):
        return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    if percentile_norm:
        p_min = np.percentile(d[valid_mask], 1)
        p_max = np.percentile(d[valid_mask], 99)
    else:
        p_min = np.min(d[valid_mask])
        p_max = np.max(d[valid_mask])

    if p_max - p_min < 1e-5:
        norm_d = np.zeros_like(d)
    else:
        norm_d = np.clip((d - p_min) / (p_max - p_min), 0.0, 1.0)

    if invert:
        norm_d = 1.0 - norm_d

    norm_d_uint8 = (norm_d * 255.0).astype(np.uint8)

    cmap_dict = {
        "inferno": cv2.COLORMAP_INFERNO,
        "magma": cv2.COLORMAP_MAGMA,
        "viridis": cv2.COLORMAP_VIRIDIS,
        "plasma": cv2.COLORMAP_PLASMA,
        "turbo": cv2.COLORMAP_TURBO,
        "jet": cv2.COLORMAP_JET,
    }
    cv_cmap = cmap_dict.get(colormap.lower(), cv2.COLORMAP_INFERNO)
    color_bgr = cv2.applyColorMap(norm_d_uint8, cv_cmap)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    return color_rgb


def generate_sample_images(output_dir: str = "samples") -> list:
    """
    Generates diverse sample benchmark images for immediate out-of-the-box testing.
    """
    os.makedirs(output_dir, exist_ok=True)
    created_paths = []

    # Sample 1: Geometric 3D scene (Spheres, Cubes, Ground plane)
    from src.depth.dataset import Procedural3DSceneGenerator
    gen = Procedural3DSceneGenerator(height=384, width=512)
    rgb1, depth1 = gen.generate_sample(seed=42)
    rgb1_uint8 = (rgb1 * 255.0).astype(np.uint8)
    p1 = os.path.join(output_dir, "sample_geometric_scene.png")
    Image.fromarray(rgb1_uint8).save(p1)
    np.save(os.path.join(output_dir, "sample_geometric_scene_depth.npy"), depth1)
    created_paths.append(p1)

    # Sample 2: Landscape with mountains and trees (gradient & perspective cues)
    h, w = 384, 512
    landscape = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky gradient (light blue to deep orange sunset)
    for y in range(int(h * 0.55)):
        ratio = y / (h * 0.55)
        r = int(240 * (1 - ratio) + 135 * ratio)
        g = int(180 * (1 - ratio) + 206 * ratio)
        b = int(220 * (1 - ratio) + 250 * ratio)
        landscape[y, :] = [r, g, b]

    # Mountains in distance
    pts_mountain = np.array([
        [0, int(h * 0.45)], [80, int(h * 0.28)], [160, int(h * 0.42)],
        [260, int(h * 0.22)], [360, int(h * 0.38)], [440, int(h * 0.25)],
        [512, int(h * 0.40)], [512, int(h * 0.6)], [0, int(h * 0.6)]
    ], dtype=np.int32)
    cv2.fillPoly(landscape, [pts_mountain], (90, 80, 110))

    # Rolling green hills (middle ground)
    pts_hill = np.array([
        [0, int(h * 0.50)], [140, int(h * 0.44)], [280, int(h * 0.52)],
        [420, int(h * 0.46)], [512, int(h * 0.50)], [512, h], [0, h]
    ], dtype=np.int32)
    cv2.fillPoly(landscape, [pts_hill], (50, 120, 60))

    # Foreground trees
    tree_colors = [(30, 85, 40), (25, 75, 35), (40, 100, 50)]
    for x_tree, y_tree, r_tree, c_tree in [
        (90, int(h * 0.68), 50, tree_colors[0]),
        (220, int(h * 0.75), 65, tree_colors[1]),
        (400, int(h * 0.70), 55, tree_colors[2]),
        (470, int(h * 0.82), 75, tree_colors[0]),
    ]:
        # Trunk
        cv2.rectangle(landscape, (x_tree - 6, y_tree), (x_tree + 6, y_tree + 70), (60, 40, 25), -1)
        # Foliage
        cv2.circle(landscape, (x_tree, y_tree), r_tree, c_tree, -1)
        cv2.circle(landscape, (x_tree - 15, y_tree + 10), int(r_tree * 0.75), c_tree, -1)
        cv2.circle(landscape, (x_tree + 15, y_tree + 10), int(r_tree * 0.75), c_tree, -1)

    p2 = os.path.join(output_dir, "sample_landscape.png")
    Image.fromarray(landscape).save(p2)
    created_paths.append(p2)

    # Sample 3: Portrait / Object foreground against background
    portrait = np.zeros((h, w, 3), dtype=np.uint8)
    # Cozy interior warm wall background
    portrait[:, :] = (180, 160, 140)
    # Background picture frame
    cv2.rectangle(portrait, (60, 40), (200, 160), (90, 60, 40), -1)
    cv2.rectangle(portrait, (70, 50), (190, 150), (220, 200, 170), -1)
    # Window with outdoor light
    cv2.rectangle(portrait, (350, 30), (480, 200), (160, 200, 230), -1)

    # Table in foreground
    cv2.rectangle(portrait, (0, int(h * 0.62)), (w, h), (110, 75, 45), -1)
    # Foreground coffee cup & plant vase
    # Vase
    cv2.ellipse(portrait, (180, int(h * 0.60)), (35, 70), 0, 0, 360, (70, 130, 150), -1)
    cv2.circle(portrait, (160, int(h * 0.40)), 25, (40, 140, 60), -1)
    cv2.circle(portrait, (200, int(h * 0.38)), 28, (45, 150, 70), -1)
    cv2.circle(portrait, (180, int(h * 0.34)), 22, (50, 160, 75), -1)

    # Coffee mug
    cv2.rectangle(portrait, (310, int(h * 0.65)), (370, int(h * 0.78)), (230, 80, 60), -1)
    cv2.ellipse(portrait, (340, int(h * 0.78)), (30, 10), 0, 0, 360, (200, 70, 50), -1)
    cv2.ellipse(portrait, (380, int(h * 0.71)), (12, 16), 0, 0, 360, (230, 80, 60), 4)

    p3 = os.path.join(output_dir, "sample_still_life.png")
    Image.fromarray(portrait).save(p3)
    created_paths.append(p3)

    return created_paths
