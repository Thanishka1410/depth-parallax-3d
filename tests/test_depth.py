import unittest
import numpy as np
import torch
import os

from src.depth.classical_estimator import ClassicalDepthEstimator
from src.depth.model import DepthUNet
from src.depth.loss import DepthLoss, ScaleInvariantLoss, compute_depth_metrics
from src.depth.dataset import Procedural3DSceneGenerator


class TestDepthEstimation(unittest.TestCase):
    def test_classical_estimator(self):
        # Create a synthetic test RGB image
        img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        estimator = ClassicalDepthEstimator(patch_size=5, guided_radius=4)
        depth = estimator.estimate_depth(img, min_depth=1.0, max_depth=10.0)

        self.assertEqual(depth.shape, (64, 64))
        self.assertTrue(np.all(depth >= 0.99))
        self.assertTrue(np.all(depth <= 10.01))
        self.assertTrue(np.all(np.isfinite(depth)))

    def test_depth_unet_architecture(self):
        model = DepthUNet(in_channels=3, min_depth=0.5, max_depth=8.0)
        x = torch.randn(2, 3, 64, 64)
        out = model(x)
        self.assertEqual(out.shape, (2, 1, 64, 64))
        self.assertTrue(torch.all(out >= 0.5))
        self.assertTrue(torch.all(out <= 8.0))

    def test_depth_loss_and_metrics(self):
        pred = torch.ones(2, 1, 32, 32) * 3.0
        target = torch.ones(2, 1, 32, 32) * 3.5

        loss_fn = DepthLoss()
        loss = loss_fn(pred, target)
        self.assertGreater(loss.item(), 0.0)

        metrics = compute_depth_metrics(pred, target)
        self.assertIn("abs_rel", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("delta1", metrics)
        self.assertAlmostEqual(metrics["delta1"], 1.0)

    def test_procedural_generator(self):
        gen = Procedural3DSceneGenerator(height=64, width=64)
        rgb, depth = gen.generate_sample(seed=123)

        self.assertEqual(rgb.shape, (64, 64, 3))
        self.assertEqual(depth.shape, (64, 64))
        self.assertTrue(np.all(depth > 0))


if __name__ == "__main__":
    unittest.main()
