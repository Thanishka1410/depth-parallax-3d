import cv2
import numpy as np
from typing import Tuple, Optional


def compute_dark_channel(image: np.ndarray, patch_size: int = 15) -> np.ndarray:
    """
    Computes the dark channel of an RGB image according to the Dark Channel Prior (He et al.).
    J_dark(x) = min_{c in {r,g,b}} (min_{y in Omega(x)} I^c(y))
    """
    # Min across RGB channels
    min_channel = np.min(image, axis=2)
    # Min over local patch
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel


def estimate_atmospheric_light(image: np.ndarray, dark_channel: np.ndarray, top_percent: float = 0.001) -> np.ndarray:
    """
    Estimates atmospheric light A from the brightest pixels in the dark channel.
    """
    h, w, c = image.shape
    num_pixels = h * w
    num_top = max(int(num_pixels * top_percent), 1)

    dark_vec = dark_channel.reshape(-1)
    img_vec = image.reshape(-1, c)

    indices = np.argsort(dark_vec)[-num_top:]
    brightest_pixels = img_vec[indices]
    # Pick the pixel with highest intensity in the original image among the candidates
    intensities = np.mean(brightest_pixels, axis=1)
    best_idx = np.argmax(intensities)
    return brightest_pixels[best_idx]


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16, eps: float = 1e-3) -> np.ndarray:
    """
    Edge-preserving guided filter (He et al. 2010).
    Refines src using the edges and structural gradients of guide.
    """
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)

    # Box filter mean
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    q = mean_a * guide + mean_b
    return q


def compute_perspective_gradient(height: int, width: int, vanishing_y: float = 0.35) -> np.ndarray:
    """
    Computes a geometric perspective prior: in standard natural photography,
    pixels towards the bottom are closer (ground plane), while pixels towards
    the vanishing horizon/top are farther away.
    """
    y_coords = np.linspace(0.0, 1.0, height)[:, None]
    # Smooth sigmoid or piecewise linear transition centered around horizon
    gradient = 1.0 - (y_coords - vanishing_y)
    gradient = np.clip(gradient, 0.05, 1.0)
    # Broadcast across width
    perspective_map = np.tile(gradient, (1, width)).astype(np.float32)
    return perspective_map


def compute_saliency_depth(image_gray: np.ndarray) -> np.ndarray:
    """
    Computes focus/contrast saliency cue: high frequency textures and contrast
    often belong to in-focus foreground subjects.
    """
    # Local variance / gradient magnitude
    grad_x = cv2.Sobel(image_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    blurred = cv2.GaussianBlur(grad_mag, (21, 21), 0)
    # Invert so high sharpness -> closer (smaller depth)
    norm_saliency = cv2.normalize(blurred, None, 0.0, 1.0, cv2.NORM_MINMAX)
    return 1.0 - norm_saliency


class ClassicalDepthEstimator:
    """
    Classical Monocular Depth Estimator (Zero-Shot, No Pretrained Models).
    Combines:
    1. Atmospheric Dark Channel Prior (Haze-to-Depth transmission model)
    2. Perspective Geometric Prior (Ground plane gradient)
    3. Saliency & Contrast Sharpness
    4. Edge-Preserving Guided Filtering with RGB guidance
    """
    def __init__(
        self,
        omega: float = 0.95,
        patch_size: int = 15,
        guided_radius: int = 16,
        guided_eps: float = 1e-3,
        weight_dcp: float = 0.55,
        weight_perspective: float = 0.35,
        weight_saliency: float = 0.10,
    ):
        self.omega = omega
        self.patch_size = patch_size
        self.guided_radius = guided_radius
        self.guided_eps = guided_eps
        self.weight_dcp = weight_dcp
        self.weight_perspective = weight_perspective
        self.weight_saliency = weight_saliency

    def estimate_depth(
        self,
        image_rgb: np.ndarray,
        invert: bool = False,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
    ) -> np.ndarray:
        """
        Estimate relative / metric depth from a single RGB image [0, 255] or [0, 1].

        Args:
            image_rgb: uint8 [0, 255] or float32 [0, 1] RGB image (H, W, 3)
            invert: If True, invert near/far relationship
            min_depth: Minimum depth in meters (near plane)
            max_depth: Maximum depth in meters (far plane)

        Returns:
            depth_map: float32 (H, W) array with depth values in [min_depth, max_depth]
        """
        if image_rgb.dtype != np.float32 and image_rgb.dtype != np.float64:
            img = image_rgb.astype(np.float32) / 255.0
        else:
            img = image_rgb.astype(np.float32)
            if img.max() > 1.0:
                img = img / 255.0

        h, w, _ = img.shape

        # 1. Dark Channel Prior Depth Cue
        dark_ch = compute_dark_channel(img, patch_size=self.patch_size)
        atm_light = estimate_atmospheric_light(img, dark_ch)
        atm_light = np.maximum(atm_light, 0.1)

        norm_img = img / atm_light
        dark_norm = compute_dark_channel(norm_img, patch_size=self.patch_size)
        raw_transmission = 1.0 - self.omega * dark_norm
        raw_transmission = np.clip(raw_transmission, 0.05, 1.0)

        # In physics: t(x) = exp(-beta * d(x)) => d(x) = -ln(t(x)) / beta
        dcp_depth = -np.log(raw_transmission)
        dcp_depth = cv2.normalize(dcp_depth, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # 2. Geometric Perspective Depth Cue
        perspective_depth = compute_perspective_gradient(h, w)
        perspective_depth = cv2.normalize(perspective_depth, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # 3. Saliency Depth Cue
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        saliency_depth = compute_saliency_depth(gray)

        # Multi-cue fused coarse depth map
        fused_depth = (
            self.weight_dcp * dcp_depth
            + self.weight_perspective * perspective_depth
            + self.weight_saliency * saliency_depth
        )
        fused_depth = cv2.normalize(fused_depth, None, 0.0, 1.0, cv2.NORM_MINMAX)

        # 4. Edge-Preserving Guided Filtering using RGB Guide
        # This aligns depth boundaries crisply with object borders
        gray_guide = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        refined_depth = guided_filter(gray_guide, fused_depth, radius=self.guided_radius, eps=self.guided_eps)

        # Bilateral / median post-smoothing to remove micro-artifacts
        refined_depth = cv2.bilateralFilter(refined_depth.astype(np.float32), d=9, sigmaColor=0.1, sigmaSpace=7)
        refined_depth = cv2.normalize(refined_depth, None, 0.0, 1.0, cv2.NORM_MINMAX)

        if invert:
            refined_depth = 1.0 - refined_depth

        # Scale to target depth range [min_depth, max_depth]
        depth_metric = min_depth + refined_depth * (max_depth - min_depth)
        return depth_metric.astype(np.float32)
