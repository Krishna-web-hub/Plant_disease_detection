import argparse
import hashlib
import json
import os

import timm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

try:
    from training.dataset import ManifestDataset, ALL_14_CROPS
    from training.engine import fit
    from training.utils import build_transforms, setup_gpu
except ImportError:
    from dataset import ManifestDataset, ALL_14_CROPS
    from engine import fit
    from utils import build_transforms, setup_gpu


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA-256 checksum for checkpoint verification (Security Pillar 4)."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_crops_arg(crops_arg: str, all_crops: list) -> list:
    """Parses --crops argument into a validated list of crop species."""
    if not crops_arg or crops_arg.lower() in ("14", "all", "14_crops"):
        return sorted(all_crops)
    try:
        n = int(crops_arg)
        if 1 <= n <= len(all_crops):
            return sorted(all_crops)[:n]
    except ValueError:
        pass
    # Comma-separated list of crop names
    specified = [c.strip() for c in crops_arg.split(",") if c.strip()]
    if specified:
        return sorted(specified)
    return sorted(all_crops)


def main():
    parser = argparse.ArgumentParser(description="Train Crop Classifier (ViT-Base 14-Crop)")
    parser.add_argument("--config", default="config/training_config.yaml")
    parser.add_argument("--crops", default="14", help="Number or list of crops: '14', 'all', or comma-separated names")
    parser.add_argument("--output-dir", default=None, help="Directory to save model checkpoints and metadata")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (AMP)")
    parser.add_argument("--no-tf32", action="store_true", help="Disable TF32 for Ampere GPUs")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint if available")
    parser.add_argument("--resume-checkpoint", type=str, default=None, help="Explicit path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cc = cfg["crop_classifier"]
    output_dir = args.output_dir or cc["output_dir"]

    epochs = args.epochs or cfg.get("epochs", 25)
    batch_size = args.batch_size or cfg.get("batch_size", 32)
    lr = args.lr or cfg.get("lr", 0.0003)
    num_workers = args.num_workers if args.num_workers is not None else cfg.get("num_workers", 4)
    device_name = args.device or cfg.get("device", "cuda")
    use_amp = not args.no_amp and cfg.get("mixed_precision", True)
    enable_tf32 = not args.no_tf32 and cfg.get("tf32", True)
    benchmark = cfg.get("benchmark", True)

    device = setup_gpu(device_name=device_name, enable_tf32=enable_tf32, benchmark=benchmark, seed=cfg.get("seed", 42))
    is_cuda = device.type == "cuda"
    pin_memory = cfg.get("pin_memory", True) and is_cuda
    persistent_workers = (num_workers > 0)

    strong_aug = cfg.get("strong_aug", True)
    train_tf, eval_tf = build_transforms(cfg["img_size"], strong_aug=strong_aug)

    # Determine target crops (Fix Step 1: Ensure full 14-crop taxonomy)
    target_crops = parse_crops_arg(args.crops, ALL_14_CROPS)
    canonical_class_to_idx = {crop: i for i, crop in enumerate(target_crops)}
    print(f"🌿 Target Taxonomy ({len(target_crops)} Crops): {target_crops}")

    train_ds = ManifestDataset(
        cc["manifest"],
        split="train",
        label_col="crop",
        transform=train_tf,
        class_to_idx=canonical_class_to_idx,
        allowed_crops=target_crops,
    )
    val_ds = ManifestDataset(
        cc["manifest"],
        split="val",
        label_col="crop",
        transform=eval_tf,
        class_to_idx=canonical_class_to_idx,
        allowed_crops=target_crops,
    )

    if len(train_ds) == 0:
        raise ValueError(f"No training samples found for crops: {target_crops} in {cc['manifest']}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    # Load and map class weights safely
    weights_dict = {}
    if os.path.isfile(cc["class_weights"]):
        try:
            with open(cc["class_weights"], "r", encoding="utf-8") as f:
                weights_dict = json.load(f)
        except Exception as e:
            print(f"⚠️ Warning reading class weights: {e}")

    ordered_classes = sorted(canonical_class_to_idx, key=canonical_class_to_idx.get)
    weight_values = [float(weights_dict.get(c, 1.0)) for c in ordered_classes]
    weight_tensor = torch.tensor(weight_values, dtype=torch.float32).to(device)

    drop_rate = cfg.get("drop_rate", 0.2)
    drop_path_rate = cfg.get("drop_path_rate", 0.15)
    model = timm.create_model(
        cc["model_name"],
        pretrained=True,
        num_classes=len(ordered_classes),
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    ).to(device)

    label_smoothing = cfg.get("label_smoothing", 0.1)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 0.05))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    early_stopping_metric = cfg.get("early_stopping_metric", "val_loss")
    freeze_epochs = cfg.get("freeze_epochs", 2)
    print(f"Crop Classifier: {cc['model_name']} | Device: {device} | Batch Size: {batch_size} | "
          f"Workers: {num_workers} | Pin Memory: {pin_memory} | Classes ({len(ordered_classes)}): {ordered_classes} | "
          f"Label Smoothing: {label_smoothing} | Drop Rate: {drop_rate} | DropPath: {drop_path_rate} | "
          f"Freeze Epochs: {freeze_epochs} | Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    best_score = fit(
        model, train_loader, val_loader, criterion, optimizer, scheduler, device,
        epochs, cfg.get("early_stopping_patience", 5), output_dir, canonical_class_to_idx,
        use_amp=use_amp, early_stopping_metric=early_stopping_metric, freeze_epochs=freeze_epochs,
        resume=args.resume, resume_checkpoint=args.resume_checkpoint
    )

    best_pt = os.path.join(output_dir, "best.pt")
    if os.path.isfile(best_pt):
        sha = compute_file_sha256(best_pt)
        print(f"✅ Training completed! Best {early_stopping_metric}: {best_score:.4f}")
        print(f"   Checkpoint: {best_pt} | SHA-256: {sha}")


if __name__ == "__main__":
    main()


