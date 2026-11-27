import os
import argparse
import time
import torch
from torch.utils.data import DataLoader
import numpy as np

from src.depth.model import DepthUNet
from src.depth.loss import DepthLoss, compute_depth_metrics
from src.depth.dataset import SyntheticDepthDataset, CustomRGBDDataset


def train_model(
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-3,
    train_size: int = 200,
    val_size: int = 40,
    save_path: str = "checkpoints/depth_unet_scratch.pt",
    rgb_dir: str = None,
    depth_dir: str = None,
    device: str = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training Monocular Depth UNet from scratch on device: {device}")
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # Dataset setup
    if rgb_dir and depth_dir:
        print(f"[*] Loading custom RGB-D dataset from {rgb_dir} and {depth_dir}")
        full_dataset = CustomRGBDDataset(rgb_dir, depth_dir)
        train_len = int(0.85 * len(full_dataset))
        val_len = len(full_dataset) - train_len
        train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_len, val_len])
    else:
        print(f"[*] Using Procedural 3D Scene Generator (train={train_size}, val={val_size})")
        train_ds = SyntheticDepthDataset(size=train_size, height=256, width=256)
        val_ds = SyntheticDepthDataset(size=val_size, height=256, width=256)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model, Optimizer, Loss
    model = DepthUNet(in_channels=3, min_depth=0.1, max_depth=10.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = DepthLoss(w_l1=1.0, w_silog=0.5, w_grad=0.5)

    best_val_loss = float("inf")

    print("\n" + "=" * 65)
    print(f"{'Epoch':^7} | {'Train Loss':^12} | {'Val Loss':^10} | {'AbsRel':^8} | {'RMSE':^8} | {'Time':^7}")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        train_loss_accum = 0.0

        for rgb, depth in train_loader:
            rgb = rgb.to(device)
            depth = depth.to(device)

            optimizer.zero_grad()
            pred_depth = model(rgb)
            loss = criterion(pred_depth, depth)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item()

        scheduler.step()
        avg_train_loss = train_loss_accum / len(train_loader)

        # Validation
        model.eval()
        val_loss_accum = 0.0
        metrics_accum = {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0}

        with torch.no_grad():
            for rgb, depth in val_loader:
                rgb = rgb.to(device)
                depth = depth.to(device)
                pred_depth = model(rgb)
                v_loss = criterion(pred_depth, depth)
                val_loss_accum += v_loss.item()

                m = compute_depth_metrics(pred_depth, depth)
                for k in metrics_accum:
                    metrics_accum[k] += m[k]

        avg_val_loss = val_loss_accum / len(val_loader)
        for k in metrics_accum:
            metrics_accum[k] /= len(val_loader)

        elapsed = time.time() - start_time
        print(
            f"{epoch:^7d} | {avg_train_loss:^12.4f} | {avg_val_loss:^10.4f} | "
            f"{metrics_accum['abs_rel']:^8.3f} | {metrics_accum['rmse']:^8.3f} | {elapsed:^6.1f}s"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "metrics": metrics_accum,
            }, save_path)

    print("=" * 65)
    print(f"[+] Training complete. Best model checkpoint saved to: {save_path}\n")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Monocular Depth U-Net from scratch (No Pretrained Models)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--train-size", type=int, default=150, help="Synthetic dataset training samples")
    parser.add_argument("--val-size", type=int, default=30, help="Synthetic dataset validation samples")
    parser.add_argument("--save-path", type=str, default="checkpoints/depth_unet_scratch.pt", help="Checkpoint save path")
    parser.add_argument("--rgb-dir", type=str, default=None, help="Custom RGB images directory")
    parser.add_argument("--depth-dir", type=str, default=None, help="Custom Depth maps directory")
    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_size=args.train_size,
        val_size=args.val_size,
        save_path=args.save_path,
        rgb_dir=args.rgb_dir,
        depth_dir=args.depth_dir,
    )
