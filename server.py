import os
import io
import base64
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.depth.classical_estimator import ClassicalDepthEstimator
from src.geometry.camera import PinholeCamera
from src.geometry.point_cloud import PointCloud
from src.parallax.animator import ParallaxAnimator
from src.utils.image_utils import depth_to_colormap

app = FastAPI(title="3D Parallax & Depth Custom Frontend Server")

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

estimator = ClassicalDepthEstimator()


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join(static_dir, "viewer.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Viewer not found</h1>", status_code=404)


@app.post("/api/predict-depth")
async def predict_depth(
    file: UploadFile = File(...),
    invert: bool = Form(False),
    min_depth: float = Form(0.5),
    max_depth: float = Form(8.0),
    colormap: str = Form("inferno"),
):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        rgb = np.array(pil_img)

        # Resize if too large
        h, w, _ = rgb.shape
        max_dim = 640
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        depth_map = estimator.estimate_depth(rgb, invert=invert, min_depth=min_depth, max_depth=max_depth)
        vis_rgb = depth_to_colormap(depth_map, colormap=colormap)

        # Encode normalized grayscale depth map as PNG base64
        d_norm = ((depth_map - min_depth) / (max_depth - min_depth) * 255.0).clip(0, 255).astype(np.uint8)
        if not invert:
            d_norm = 255 - d_norm  # Invert for Three.js extrusion (white = near)

        _, buf_d = cv2.imencode(".png", d_norm)
        depth_b64 = base64.b64encode(buf_d).decode("utf-8")

        _, buf_vis = cv2.imencode(".png", cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))
        vis_b64 = base64.b64encode(buf_vis).decode("utf-8")

        return {
            "status": "success",
            "width": rgb.shape[1],
            "height": rgb.shape[0],
            "depth_b64": f"data:image/png;base64,{depth_b64}",
            "colormap_b64": f"data:image/png;base64,{vis_b64}",
            "min_depth": float(depth_map.min()),
            "max_depth": float(depth_map.max()),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/export-ply")
async def export_ply(
    file: UploadFile = File(...),
    min_depth: float = Form(0.5),
    max_depth: float = Form(8.0),
    step: int = Form(2),
):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        rgb = np.array(pil_img)

        depth = estimator.estimate_depth(rgb, min_depth=min_depth, max_depth=max_depth)
        pcd = PointCloud.from_rgbd(rgb, depth, subsample_step=step)

        buf = io.BytesIO()
        temp_file = "temp_cloud.ply"
        pcd.save_ply(temp_file, binary=True)
        with open(temp_file, "rb") as f:
            buf.write(f.read())
        if os.path.exists(temp_file):
            os.remove(temp_file)

        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/octet-stream",
            headers={"Content-Disposition": "attachment; filename=model.ply"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate-parallax")
async def generate_parallax(
    file: UploadFile = File(...),
    trajectory: str = Form("circle"),
    amplitude: float = Form(0.08),
    frames: int = Form(24),
    fps: int = Form(20),
):
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        rgb = np.array(pil_img)

        # Scale down for speed
        h, w, _ = rgb.shape
        if max(h, w) > 480:
            scale = 480 / float(max(h, w))
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        depth = estimator.estimate_depth(rgb, min_depth=0.5, max_depth=8.0)
        animator = ParallaxAnimator()
        rendered_frames = animator.render_frames(
            rgb=rgb,
            depth=depth,
            num_frames=frames,
            trajectory_type=trajectory,
            amplitude=amplitude,
            inpaint_holes=True,
        )

        temp_gif = "temp_parallax.gif"
        animator.save_gif(rendered_frames, temp_gif, fps=fps)
        buf = io.BytesIO()
        with open(temp_gif, "rb") as f:
            buf.write(f.read())
        if os.path.exists(temp_gif):
            os.remove(temp_gif)

        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="image/gif",
            headers={"Content-Disposition": f"attachment; filename=parallax_{trajectory}.gif"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"[*] Starting Custom Frontend Server on http://0.0.0.0:{port}")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
