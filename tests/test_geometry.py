import unittest
import numpy as np
import tempfile
import os

from src.geometry.camera import PinholeCamera
from src.geometry.point_cloud import PointCloud
from src.geometry.mesh import Mesh3D
from src.parallax.warper import DepthWarper
from src.parallax.animator import ParallaxAnimator


class TestGeometryAndParallax(unittest.TestCase):
    def test_camera_projection(self):
        cam = PinholeCamera(width=64, height=64, fov_deg=60.0)
        depth = np.ones((64, 64), dtype=np.float32) * 5.0
        pts_3d = cam.unproject_depth(depth)

        self.assertEqual(pts_3d.shape, (64, 64, 3))
        # Center pixel (cx, cy) should have X ~= 0, Y ~= 0, Z = 5.0
        center_pt = pts_3d[32, 32]
        self.assertAlmostEqual(center_pt[2], 5.0, places=3)

    def test_point_cloud_export(self):
        rgb = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        depth = np.ones((32, 32), dtype=np.float32) * 3.0

        pcd = PointCloud.from_rgbd(rgb, depth)
        self.assertEqual(len(pcd.points), 32 * 32)

        tmp_path = tempfile.mktemp(suffix=".ply")
        try:
            pcd.save_ply(tmp_path, binary=True)
            self.assertTrue(os.path.exists(tmp_path))
            self.assertTrue(os.path.getsize(tmp_path) > 0)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_mesh_generation(self):
        rgb = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        depth = np.ones((32, 32), dtype=np.float32) * 3.0
        mesh = Mesh3D.from_rgbd(rgb, depth, step=2)

        self.assertGreater(len(mesh.vertices), 0)
        self.assertGreater(len(mesh.faces), 0)

    def test_depth_warper_and_animator(self):
        rgb = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        depth = np.ones((32, 32), dtype=np.float32) * 3.0

        warper = DepthWarper()
        warped_rgb, warped_depth, holes = warper.warp_view(rgb, depth, tx=0.05, ty=0.0)
        self.assertEqual(warped_rgb.shape, (32, 32, 3))

        animator = ParallaxAnimator()
        poses = animator.generate_trajectory(num_frames=5, trajectory_type="circle")
        self.assertEqual(len(poses), 5)


if __name__ == "__main__":
    unittest.main()
