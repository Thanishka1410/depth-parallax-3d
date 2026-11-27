# 🌌 Monocular Depth Estimation & 3D Photo Parallax

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776ab.svg?logo=python)](https://python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Google Colab](https://img.shields.io/badge/Google_Colab-Ready-orange.svg?logo=googlecolab)](Depth_Parallax_3D_Colab.ipynb)

A complete **Computer Vision + 3D Computer Graphics** pipeline connecting single 2D images to real 3D geometry and cinematic parallax effects — built **entirely without pretrained neural models** (no MiDaS, no Depth Anything, no ZoeDepth).

---

## 🌟 Key Features

1. **Monocular Depth Estimation From Scratch**:
   - **Physics & Geometric Priors (Zero-Shot / Fast CPU)**:
     - Atmospheric **Dark Channel Prior (DCP)** haze-to-depth transmission model:
       $$t(x) = e^{-\beta d(x)} \implies d(x) \propto -\ln(t(x))$$
     - Perspective geometry ground-plane prior.
     - Saliency / high-frequency focal contrast cue.
     - **RGB-Guided Bilateral Filter** (He et al.) to crisply align depth boundaries with real visual edges without bleeding.
   - **Custom Deep Learning U-Net (GPU / Google Colab)**:
     - 4-level convolutional encoder-decoder with residual blocks and skip connections.
     - **Scale-Invariant Logarithmic Loss** (Eigen et al., NeurIPS 2014) + **Gradient Difference Edge Loss**.
     - Built-in **Procedural 3D Scene Generator** that renders analytical 3D scenes (ground plane, spheres, cubes, lighting) on-the-fly for immediate training without downloading massive datasets.

2. **3D Geometry & Reconstruction**:
   - **Pinhole Camera Backprojection**:
     $$X = (u - c_x) \cdot \frac{Z}{f_x}, \quad Y = (v - c_y) \cdot \frac{Z}{f_y}, \quad Z = Z$$
   - **Point Cloud Generator**: Exports colored 3D point clouds in standard Stanford `.ply` (binary & ASCII) and `.obj`.
   - **Adaptive Discontinuity-Filtered 3D Mesh**: Regular grid triangulation with adaptive edge-dropping threshold to eliminate ugly "rubber-sheet" stretching across foreground-background silhouettes.

3. **3D Parallax Photo Effect (Novel View Synthesis)**:
   - Rigid camera trajectory synthesis: **Circle Orbit**, **Horizontal Pan**, **Vertical Tilt**, **Dolly-Zoom (Vertigo effect)**, and **Figure-8**.
   - Forward 3D warping with **Z-buffering** for occlusion resolution.
   - **Disocclusion Inpainting** using Navier-Stokes / Fast Marching Telea inpainting to seamlessly fill gaps revealed behind moving foreground subjects.
   - Looping animated GIF and MP4 video export.

4. **Interactive Interfaces**:
   - **Interactive Web App** (`app.py` via Streamlit): Upload any image, inspect depth maps, live-tune parameters, generate parallax animations, and download 3D models.
   - **Three.js WebGL 3D Viewer** (`static/viewer.html`): Open directly in any web browser to rotate, pan, and zoom the 3D point cloud and textured mesh in real-time.
   - **Google Colab Notebook** (`Depth_Parallax_3D_Colab.ipynb`): 1-click training and evaluation on free Colab GPUs.
   - **Modular CLI Tool** (`cli.py`): Full command-line interface for batch processing and automated pipelines.

---

## 📁 Repository Structure

```
depth-parallax-3d/
├── Depth_Parallax_3D_Colab.ipynb    # Complete Google Colab notebook for GPU training & demo
├── app.py                           # Full-featured Streamlit interactive studio
├── cli.py                           # Command-line interface for predict / 3d / parallax
├── train.py                         # PyTorch training script from scratch (procedural / custom RGB-D)
├── requirements.txt                 # Project dependencies
├── src/
│   ├── depth/
│   │   ├── classical_estimator.py   # Atmospheric DCP, perspective & guided filter depth
│   │   ├── model.py                 # DepthUNet architecture (from scratch)
│   │   ├── loss.py                  # ScaleInvariantLoss, GradientLoss, metrics (AbsRel, RMSE)
│   │   └── dataset.py               # Procedural 3D ray-traced scene generator & RGB-D loader
│   ├── geometry/
│   │   ├── camera.py                # Pinhole camera model, intrinsics, 2D<->3D projection
│   │   ├── point_cloud.py           # PointCloud class with binary/ASCII PLY & OBJ exporter
│   │   └── mesh.py                  # 3D surface mesh with occlusion edge-discontinuity removal
│   ├── parallax/
│   │   ├── warper.py                # 3D image warper, Z-buffering, and disocclusion inpainting
│   │   └── animator.py              # Camera trajectory generator -> looping GIF & MP4
│   └── utils/
│       └── image_utils.py           # Colormaps (inferno, magma, etc.), loader, benchmark samples
├── static/
│   └── viewer.html                  # Interactive Three.js WebGL 3D Point Cloud Viewer
├── samples/                         # Built-in benchmark test images
└── tests/
    ├── test_depth.py                # Unit tests for depth estimators & loss
    └── test_geometry.py             # Unit tests for camera, mesh, warper & animator
```

---

## 🚀 Getting Started

### 1. Installation

```bash
cd depth-parallax-3d
pip install -r requirements.txt
```

### 2. Run in Google Colab (Recommended for GPU Training)
Since training deep neural networks benefits from a GPU:
1. Upload the project folder or the notebook `Depth_Parallax_3D_Colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run the cells sequentially to train `DepthUNet` from scratch, unproject 3D point clouds, and render 3D parallax GIFs!

### 3. Run Locally (Fast CPU Mode — Zero-Shot Classical Depth)
If running on a laptop without a dedicated GPU, you can immediately run the **Physics-Based Classical Estimator** without any model training!

#### Launch the Interactive Web Studio:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

#### Open the Three.js Interactive 3D Viewer:
Simply open `static/viewer.html` in Chrome, Edge, or Firefox!
- Drag and drop your image and depth map.
- Orbit, zoom, and pan in real-time 3D space with your mouse.

---

## 💻 CLI Usage Examples

### 1. Generate Benchmark Samples
```bash
python cli.py samples --output-dir samples
```

### 2. Predict Depth Map (Classical Zero-Shot)
```bash
python cli.py predict --image samples/sample_landscape.png --output output/depth_landscape.png --colormap inferno
```

### 3. Export 3D Point Cloud (.ply)
```bash
python cli.py export-3d --image samples/sample_geometric_scene.png --output output/scene_cloud.ply --type pointcloud --step 2
```
*You can open the resulting `.ply` file in MeshLab, Blender, or CloudCompare.*

### 4. Export 3D Surface Mesh (.obj)
```bash
python cli.py export-3d --image samples/sample_still_life.png --output output/scene_mesh.obj --type mesh --edge-thresh 0.25
```

### 5. Synthesize 3D Parallax Photo Effect (Animated GIF)
```bash
python cli.py parallax --image samples/sample_still_life.png --output output/parallax_circle.gif --trajectory circle --frames 30 --fps 20 --amplitude 0.08
```

### 6. Train Custom Neural Network from Scratch (Colab / GPU)
```bash
python train.py --epochs 12 --batch-size 8 --train-size 200 --val-size 40 --save-path checkpoints/depth_unet_scratch.pt
```

---

## 🔬 Mathematical Formulations

### 1. Atmospheric Haze & Dark Channel Depth Prior
In atmospheric scattering theory:
$$I(x) = J(x)t(x) + A(1 - t(x))$$
where $I$ is the observed image, $J$ is scene radiance, $A$ is atmospheric light, and $t(x)$ is transmission.
According to the Dark Channel Prior:
$$J^{\text{dark}}(x) = \min_{c \in \{r,g,b\}} \left( \min_{y \in \Omega(x)} \frac{I^c(y)}{A^c} \right) \approx 0$$
Thus, transmission is estimated as:
$$t(x) = 1 - \omega \cdot J^{\text{dark}}(x)$$
Because transmission decays exponentially with distance ($t(x) = e^{-\beta d(x)}$), relative depth is given by:
$$d(x) \propto -\ln(t(x))$$

### 2. Scale-Invariant Depth Loss (Eigen et al.)
Let $y_i$ be the predicted depth and $y_i^*$ be ground truth depth at pixel $i$. Defining $d_i = \ln(y_i) - \ln(y_i^*)$:
$$\mathcal{L}_{\text{SI}}(y, y^*) = \frac{1}{n}\sum_{i=1}^n d_i^2 - \frac{\lambda}{n^2}\left(\sum_{i=1}^n d_i\right)^2$$
This ensures the network optimizes relative depth relationships and geometry regardless of global scale factor shifts.

### 3. Pinhole Backprojection
With focal lengths $(f_x, f_y)$ and principal center $(c_x, c_y)$:
$$\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = Z \cdot \begin{bmatrix} (u - c_x) / f_x \\ (v - c_y) / f_y \\ 1 \end{bmatrix}$$

---

## 🧪 Running Unit Tests

Run the test suite to verify that all algorithms, camera backprojections, and file exporters work correctly:
```bash
python -m unittest discover tests
```
*All 8 tests execute in under 1 second on CPU.*

---

## 📄 License
This project is released under the MIT Open Source License.

project link:https://depth-parallax-3d-nn4p7zcselsxuxz9q8vppy.streamlit.app/
