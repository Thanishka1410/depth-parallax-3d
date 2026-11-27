import os
import argparse
import cv2
import numpy as np
from PIL import Image
import torch

from src.depth.classical_estimator import ClassicalDepthEstimator
from src.depth.model import DepthUNet
from src.geometry.camera import PinholeCamera
from src.geometry.point_cloud import PointCloud
from src.geometry.mesh import Mesh3D
from src.parallax.animator import ParallaxAnimator
from src.utils.image_utils import load_image, depth_to_colormap, generate_sample_images


def get_depth_map(
    image_path: str,
    method: str = "classical",
    model_checkpoint: str = "checkpoints/depth_unet_scratch.pt",
    invert: bool = False,
    min_depth: float = 0.5,
    max_depth: float = 8.0,
) -> np.ndarray:
    """Predicts depth map using either Classical Estimator or Custom Trained U-Net."""
    rgb = load_image(image_path)

    if method == "classical":
        estimator = ClassicalDepthEstimator()
        depth = estimator.estimate_depth(rgb, invert=invert, min_depth=min_depth, max_depth=max_depth)
    elif method == "neural":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = DepthUNet(in_channels=3, min_depth=min_depth, max_depth=max_depth).to(device)

        if os.path.exists(model_checkpoint):
            ckpt = torch.load(model_checkpoint, map_location=device)
            if "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                model.load_state_dict(ckpt)
            print(f"[*] Loaded trained model from {model_checkpoint}")
        else:
            print(f"[!] Warning: Checkpoint {model_checkpoint} not found. Using freshly initialized DepthUNet.")

        model.eval()
        h, w, _ = rgb.shape
        # Resize to multiple of 32 for UNet
        net_h = (h // 32) * 32
        net_w = (w // 32) * 32
        img_resized = cv2.resize(rgb, (net_w, net_h)).astype(np.float32) / 255.0
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(tensor).squeeze().cpu().numpy()

        depth = cv2.resize(pred, (w, h))
        if invert:
            depth = max_depth + min_depth - depth
    else:
        raise ValueError(f"Unknown depth estimation method: {method}")

    return depth


def cmd_predict(args):
    print(f"[*] Predicting depth for {args.image} using method '{args.method}'...")
    rgb = load_image(args.image)
    depth = get_depth_map(
        args.image,
        method=args.method,
        model_checkpoint=args.checkpoint,
        invert=args.invert,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    colormap_img = depth_to_colormap(depth, colormap=args.colormap)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    Image.fromarray(colormap_img).save(args.output)
    print(f"[+] Saved depth visualization to: {args.output}")

    if args.save_raw:
        raw_path = os.path.splitext(args.output)[0] + "_depth.npy"
        np.save(raw_path, depth)
        print(f"[+] Saved raw depth array to: {raw_path}")


def cmd_export_3d(args):
    print(f"[*] Generating 3D geometry for {args.image}...")
    rgb = load_image(args.image)
    depth = get_depth_map(
        args.image,
        method=args.method,
        model_checkpoint=args.checkpoint,
        invert=args.invert,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    h, w, _ = rgb.shape
    camera = PinholeCamera(width=w, height=h, fov_deg=args.fov)

    ext = os.path.splitext(args.output)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    if args.type == "pointcloud":
        pcd = PointCloud.from_rgbd(rgb, depth, camera=camera, subsample_step=args.step)
        if ext == ".obj":
            pcd.save_obj(args.output)
        else:
            pcd.save_ply(args.output, binary=True)
        print(f"[+] Saved 3D Point Cloud ({len(pcd.points)} vertices) to: {args.output}")
    elif args.type == "mesh":
        mesh = Mesh3D.from_rgbd(rgb, depth, camera=camera, step=args.step, depth_edge_thresh=args.edge_thresh)
        if ext == ".obj":
            mesh.save_obj(args.output)
        else:
            mesh.save_ply(args.output)
        print(f"[+] Saved 3D Mesh ({len(mesh.vertices)} vertices, {len(mesh.faces)} faces) to: {args.output}")


def cmd_parallax(args):
    print(f"[*] Synthesizing 3D parallax photo effect ({args.trajectory}) for {args.image}...")
    rgb = load_image(args.image)
    depth = get_depth_map(
        args.image,
        method=args.method,
        model_checkpoint=args.checkpoint,
        invert=args.invert,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    animator = ParallaxAnimator()
    frames = animator.render_frames(
        rgb=rgb,
        depth=depth,
        num_frames=args.frames,
        trajectory_type=args.trajectory,
        amplitude=args.amplitude,
        inpaint_holes=not args.no_inpaint,
    )

    ext = os.path.splitext(args.output)[1].lower()
    if ext == ".mp4":
        animator.save_mp4(frames, args.output, fps=args.fps)
    else:
        animator.save_gif(frames, args.output, fps=args.fps)

    print(f"[+] Saved 3D parallax animation ({len(frames)} frames) to: {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Monocular Depth Estimation & 3D Photo Effect (No Pretrained Models)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: predict
    p_pred = subparsers.add_parser("predict", help="Predict depth map from single image")
    p_pred.add_argument("--image", type=str, required=True, help="Path to input image")
    p_pred.add_argument("--output", type=str, default="output/depth_map.png", help="Output colormap path")
    p_pred.add_argument("--method", choices=["classical", "neural"], default="classical", help="Depth estimation algorithm")
    p_pred.add_argument("--checkpoint", type=str, default="checkpoints/depth_unet_scratch.pt", help="Trained U-Net weights")
    p_pred.add_argument("--colormap", type=str, default="inferno", help="Colormap (inferno, magma, viridis, turbo)")
    p_pred.add_argument("--invert", action="store_true", help="Invert depth relationship")
    p_pred.add_argument("--min-depth", type=float, default=0.5, help="Near plane depth (m)")
    p_pred.add_argument("--max-depth", type=float, default=8.0, help="Far plane depth (m)")
    p_pred.add_argument("--save-raw", action="store_true", help="Save raw depth as .npy array")
    p_pred.set_defaults(func=cmd_predict)

    # Subcommand: export 3D
    p_3d = subparsers.add_parser("export-3d", help="Export 3D Point Cloud or Mesh (.ply / .obj)")
    p_3d.add_argument("--image", type=str, required=True, help="Input RGB image")
    p_3d.add_argument("--output", type=str, default="output/scene.ply", help="Output 3D file (.ply or .obj)")
    p_3d.add_argument("--type", choices=["pointcloud", "mesh"], default="pointcloud", help="3D representation type")
    p_3d.add_argument("--method", choices=["classical", "neural"], default="classical")
    p_3d.add_argument("--checkpoint", type=str, default="checkpoints/depth_unet_scratch.pt")
    p_3d.add_argument("--fov", type=float, default=60.0, help="Camera FOV in degrees")
    p_3d.add_argument("--step", type=int, default=2, help="Vertex subsample stride")
    p_3d.add_argument("--edge-thresh", type=float, default=0.25, help="Depth edge discontinuity threshold")
    p_3d.add_argument("--invert", action="store_true")
    p_3d.add_argument("--min-depth", type=float, default=0.5)
    p_3d.add_argument("--max-depth", type=float, default=8.0)
    p_3d.set_defaults(func=cmd_export_3d)

    # Subcommand: parallax
    p_par = subparsers.add_parser("parallax", help="Generate 3D parallax photo effect video or GIF")
    p_par.add_argument("--image", type=str, required=True, help="Input RGB image")
    p_par.add_argument("--output", type=str, default="output/parallax.gif", help="Output GIF or MP4 path")
    p_par.add_argument("--trajectory", choices=["circle", "horizontal", "vertical", "dolly_zoom", "figure8"], default="circle")
    p_par.add_argument("--frames", type=int, default=30, help="Number of animation frames")
    p_par.add_argument("--fps", type=int, default=20, help="Animation frames per second")
    p_par.add_argument("--amplitude", type=float, default=0.08, help="Camera movement amplitude")
    p_par.add_argument("--method", choices=["classical", "neural"], default="classical")
    p_par.add_argument("--checkpoint", type=str, default="checkpoints/depth_unet_scratch.pt")
    p_par.add_argument("--invert", action="store_true")
    p_par.add_argument("--no-inpaint", action="store_true", help="Disable disocclusion hole inpainting")
    p_par.add_argument("--min-depth", type=float, default=0.5)
    p_par.add_argument("--max-depth", type=float, default=8.0)
    p_par.set_defaults(func=cmd_parallax)

    # Subcommand: samples
    p_sam = subparsers.add_parser("samples", help="Generate benchmark sample images")
    p_sam.add_argument("--output-dir", type=str, default="samples")
    p_sam.set_defaults(func=lambda args: generate_sample_images(args.output_dir))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
