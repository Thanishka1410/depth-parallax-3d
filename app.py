import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import tempfile

from src.depth.classical_estimator import ClassicalDepthEstimator
from src.depth.model import DepthUNet
from src.geometry.camera import PinholeCamera
from src.geometry.point_cloud import PointCloud
from src.geometry.mesh import Mesh3D
from src.parallax.animator import ParallaxAnimator
from src.utils.image_utils import depth_to_colormap, generate_sample_images, load_image

# Page configuration
st.set_page_config(
    page_title="3D Parallax Photo & Depth Studio",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌌 Monocular Depth Estimation & 3D Photo Parallax")
st.markdown("""
Connect 2D images to 3D geometry **without pretrained models** (no MiDaS, no Depth Anything).
Estimate depth using **Atmospheric Physics & Geometric Priors** or a **Custom U-Net trained from scratch**,
then reconstruct 3D Point Clouds, 3D Meshes, and generate cinematic 3D Parallax Photo effects!
""")

# Sidebar settings
st.sidebar.header("⚙️ Configuration")

depth_mode = st.sidebar.radio(
    "Depth Estimation Engine:",
    ["Physics & Geometry Prior (Zero-Shot, Fast CPU)", "Custom U-Net (From Scratch / Colab)"],
    index=0,
)

sample_options = ["Upload my own image", "Sample 1: Geometric 3D Scene", "Sample 2: Mountain Landscape", "Sample 3: Still Life Room"]
selected_input = st.sidebar.selectbox("Input Image Source:", sample_options)

# Ensure sample files exist
samples_dir = "samples"
os.makedirs(samples_dir, exist_ok=True)
sample_map = {
    "Sample 1: Geometric 3D Scene": os.path.join(samples_dir, "sample_geometric_scene.png"),
    "Sample 2: Mountain Landscape": os.path.join(samples_dir, "sample_landscape.png"),
    "Sample 3: Still Life Room": os.path.join(samples_dir, "sample_still_life.png"),
}
if not os.path.exists(sample_map["Sample 1: Geometric 3D Scene"]):
    generate_sample_images(samples_dir)

# Load selected image
input_rgb = None
if selected_input == "Upload my own image":
    uploaded_file = st.sidebar.file_uploader("Upload an image (JPG, PNG)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        input_rgb = np.array(pil_img)
else:
    path = sample_map[selected_input]
    if os.path.exists(path):
        input_rgb = load_image(path)

# Depth adjustment parameters
st.sidebar.subheader("Depth Controls")
min_depth = st.sidebar.slider("Near Plane Depth (m)", 0.1, 3.0, 0.5, 0.1)
max_depth = st.sidebar.slider("Far Plane Depth (m)", 3.0, 20.0, 8.0, 0.5)
invert_depth = st.sidebar.checkbox("Invert Depth (Swap Near/Far)", value=False)
colormap_name = st.sidebar.selectbox("Depth Visualization Colormap", ["inferno", "magma", "viridis", "turbo", "plasma"], index=0)

# Parallax parameters
st.sidebar.subheader("3D Parallax Animation")
trajectory = st.sidebar.selectbox("Camera Trajectory", ["circle", "horizontal", "vertical", "dolly_zoom", "figure8"], index=0)
amplitude = st.sidebar.slider("Motion Amplitude", 0.02, 0.20, 0.08, 0.01)
num_frames = st.sidebar.slider("Animation Frames", 15, 60, 24, 1)
fps = st.sidebar.slider("Frames Per Second (FPS)", 10, 30, 20, 1)

if input_rgb is None:
    st.info("👈 Please select a sample image from the sidebar or upload your own image to get started!")
else:
    # Resize large images for interactive performance
    h, w, _ = input_rgb.shape
    max_side = 512
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = int(w * scale)
        new_h = int(h * scale)
        input_rgb = cv2.resize(input_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 1. Depth Estimation
    with st.spinner("Calculating Monocular Depth Map..."):
        if "Physics" in depth_mode:
            estimator = ClassicalDepthEstimator()
            depth_map = estimator.estimate_depth(input_rgb, invert=invert_depth, min_depth=min_depth, max_depth=max_depth)
        else:
            # Neural mode
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = DepthUNet(in_channels=3, min_depth=min_depth, max_depth=max_depth).to(device)
            ckpt_path = "checkpoints/depth_unet_scratch.pt"
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
                st.sidebar.success("Loaded trained U-Net checkpoint!")
            else:
                st.sidebar.warning("Note: No checkpoint found. Using freshly initialized DepthUNet. (Train in Colab for optimal neural weights!)")

            model.eval()
            net_h = (input_rgb.shape[0] // 32) * 32
            net_w = (input_rgb.shape[1] // 32) * 32
            img_resized = cv2.resize(input_rgb, (net_w, net_h)).astype(np.float32) / 255.0
            tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(tensor).squeeze().cpu().numpy()
            depth_map = cv2.resize(pred, (input_rgb.shape[1], input_rgb.shape[0]))
            if invert_depth:
                depth_map = max_depth + min_depth - depth_map

    depth_vis = depth_to_colormap(depth_map, colormap=colormap_name)

    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["🖼️ Depth Estimation", "🎬 3D Parallax Photo Effect", "🧊 3D Geometry (Point Cloud / Mesh)"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original 2D Image")
            st.image(input_rgb, use_container_width=True)
            st.caption(f"Resolution: {input_rgb.shape[1]} x {input_rgb.shape[0]} px")

        with col2:
            st.subheader(f"Predicted Depth Map ({colormap_name})")
            st.image(depth_vis, use_container_width=True)
            st.caption(f"Depth range: [{depth_map.min():.2f}m, {depth_map.max():.2f}m]")

    with tab2:
        st.subheader("3D Parallax Photo Effect (Novel View Synthesis)")
        st.markdown("Simulates camera translation and rotation in 3D space with Z-buffering and disocclusion hole inpainting.")

        if st.button("🚀 Render 3D Parallax Animation", type="primary"):
            with st.spinner(f"Synthesizing {num_frames} novel camera viewpoints ({trajectory} trajectory)..."):
                animator = ParallaxAnimator()
                frames = animator.render_frames(
                    rgb=input_rgb,
                    depth=depth_map,
                    num_frames=num_frames,
                    trajectory_type=trajectory,
                    amplitude=amplitude,
                    inpaint_holes=True,
                )

                temp_gif_path = tempfile.mktemp(suffix=".gif")
                animator.save_gif(frames, temp_gif_path, fps=fps)

                col_anim1, col_anim2 = st.columns([2, 1])
                with col_anim1:
                    st.image(temp_gif_path, caption=f"3D Parallax Effect ({trajectory.capitalize()} Orbit)", use_container_width=True)
                with col_anim2:
                    with open(temp_gif_path, "rb") as f:
                        gif_bytes = f.read()
                    st.download_button(
                        label="⬇️ Download Animated GIF",
                        data=gif_bytes,
                        file_name=f"parallax_{trajectory}.gif",
                        mime="image/gif",
                    )
                    st.success("Animation rendered successfully!")

    with tab3:
        st.subheader("3D Point Cloud & Mesh Geometry")
        st.markdown("Unprojects 2D pixels with depth coordinates into $(X, Y, Z)$ 3D Euclidean space using pinhole camera geometry.")

        col_geom1, col_geom2 = st.columns(2)
        with col_geom1:
            st.markdown("### Export 3D Point Cloud")
            subsample = st.slider("Subsampling Step (1 = full detail, 2 = fast)", 1, 4, 1)
            if st.button("Generate & Download Point Cloud (.ply)"):
                with st.spinner("Generating 3D Point Cloud..."):
                    pcd = PointCloud.from_rgbd(input_rgb, depth_map, subsample_step=subsample)
                    temp_ply_path = tempfile.mktemp(suffix=".ply")
                    pcd.save_ply(temp_ply_path, binary=True)

                    with open(temp_ply_path, "rb") as f:
                        ply_bytes = f.read()
                    st.download_button(
                        label=f"⬇️ Download PLY Point Cloud ({len(pcd.points):,} points)",
                        data=ply_bytes,
                        file_name="model_pointcloud.ply",
                        mime="application/octet-stream",
                    )
                    st.info(f"Generated {len(pcd.points):,} 3D points. Open in MeshLab, Blender, or CloudCompare!")

        with col_geom2:
            st.markdown("### Export 3D Surface Mesh")
            mesh_step = st.slider("Mesh Grid Resolution (step)", 1, 4, 2)
            edge_threshold = st.slider("Discontinuity Edge Threshold", 0.1, 0.6, 0.25, 0.05)
            if st.button("Generate & Download 3D Mesh (.obj)"):
                with st.spinner("Constructing 3D surface mesh with occlusion edge-filtering..."):
                    mesh = Mesh3D.from_rgbd(input_rgb, depth_map, step=mesh_step, depth_edge_thresh=edge_threshold)
                    temp_obj_path = tempfile.mktemp(suffix=".obj")
                    mesh.save_obj(temp_obj_path)

                    with open(temp_obj_path, "rb") as f:
                        obj_bytes = f.read()
                    st.download_button(
                        label=f"⬇️ Download 3D OBJ Mesh ({len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces)",
                        data=obj_bytes,
                        file_name="model_mesh.obj",
                        mime="text/plain",
                    )
                    st.info(f"Generated {len(mesh.faces):,} triangular faces with no stretching across depth edges.")
