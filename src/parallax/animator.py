import numpy as np
from PIL import Image
import cv2
import os
from typing import List, Optional
from src.parallax.warper import DepthWarper
from src.geometry.camera import PinholeCamera


class ParallaxAnimator:
    """
    Renders cinematic 3D camera animations (Parallax Photo Effect)
    into looped animated GIFs and MP4 videos.
    """
    def __init__(self, camera: Optional[PinholeCamera] = None):
        self.warper = DepthWarper(camera=camera)

    def generate_trajectory(
        self,
        num_frames: int = 30,
        trajectory_type: str = "circle",
        amplitude_x: float = 0.08,
        amplitude_y: float = 0.05,
        amplitude_z: float = 0.05,
    ) -> List[dict]:
        """
        Generates camera pose trajectory list with translations and rotations.

        Trajectory types:
        - 'circle': Orbits in a smooth 3D circle
        - 'horizontal': Smooth horizontal pan (left-right-left)
        - 'vertical': Smooth vertical tilt (up-down-up)
        - 'dolly_zoom': Forward-backward camera zoom
        - 'figure8': Lissajous figure-8 curve
        """
        poses = []
        t = np.linspace(0.0, 2.0 * np.pi, num_frames, endpoint=False)

        for i in range(num_frames):
            phase = t[i]
            if trajectory_type == "circle":
                tx = amplitude_x * np.cos(phase)
                ty = amplitude_y * np.sin(phase)
                tz = 0.0
                yaw = np.degrees(-tx * 0.4)
                pitch = np.degrees(ty * 0.4)
            elif trajectory_type == "horizontal":
                tx = amplitude_x * np.sin(phase)
                ty = 0.0
                tz = 0.0
                yaw = np.degrees(-tx * 0.5)
                pitch = 0.0
            elif trajectory_type == "vertical":
                tx = 0.0
                ty = amplitude_y * np.sin(phase)
                tz = 0.0
                yaw = 0.0
                pitch = np.degrees(ty * 0.5)
            elif trajectory_type == "dolly_zoom":
                tx = 0.0
                ty = 0.0
                tz = amplitude_z * (np.cos(phase) - 1.0) * 0.5
                yaw = 0.0
                pitch = 0.0
            elif trajectory_type == "figure8":
                tx = amplitude_x * np.sin(phase)
                ty = amplitude_y * np.sin(2.0 * phase) * 0.5
                tz = 0.0
                yaw = np.degrees(-tx * 0.4)
                pitch = np.degrees(ty * 0.4)
            else:
                raise ValueError(f"Unknown trajectory type: {trajectory_type}")

            poses.append({
                "tx": float(tx),
                "ty": float(ty),
                "tz": float(tz),
                "pitch_deg": float(pitch),
                "yaw_deg": float(yaw),
                "roll_deg": 0.0,
            })

        return poses

    def render_frames(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        num_frames: int = 30,
        trajectory_type: str = "circle",
        amplitude: float = 0.10,
        inpaint_holes: bool = True,
    ) -> List[np.ndarray]:
        """
        Renders all RGB animation frames along the chosen camera trajectory.
        """
        poses = self.generate_trajectory(
            num_frames=num_frames,
            trajectory_type=trajectory_type,
            amplitude_x=amplitude,
            amplitude_y=amplitude * 0.65,
            amplitude_z=amplitude * 0.5,
        )

        frames = []
        for pose in poses:
            warped_rgb, _, _ = self.warper.warp_view(
                rgb=rgb,
                depth=depth,
                tx=pose["tx"],
                ty=pose["ty"],
                tz=pose["tz"],
                pitch_deg=pose["pitch_deg"],
                yaw_deg=pose["yaw_deg"],
                roll_deg=pose["roll_deg"],
                inpaint_holes=inpaint_holes,
            )
            frames.append(warped_rgb)

        return frames

    def save_gif(
        self,
        frames: List[np.ndarray],
        output_path: str,
        fps: int = 20,
    ) -> str:
        """Saves animation frames as an optimized looping GIF."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        pil_images = [Image.fromarray(f) for f in frames]
        duration_ms = int(1000.0 / fps)

        pil_images[0].save(
            output_path,
            save_all=True,
            append_images=pil_images[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return output_path

    def save_mp4(
        self,
        frames: List[np.ndarray],
        output_path: str,
        fps: int = 30,
    ) -> str:
        """Saves animation frames as an MP4 video file using OpenCV."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        h, w, _ = frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        for f in frames:
            bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            writer.write(bgr)

        writer.release()
        return output_path
