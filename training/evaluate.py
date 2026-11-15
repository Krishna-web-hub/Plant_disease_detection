"""Comprehensive Model Evaluation & Multi-Class ROC Curve Analysis.

Computes:
1. One-vs-Rest (OvR) ROC curve coordinates (FPR, TPR, thresholds) for each class
2. Class-specific ROC-AUC, Macro-averaged ROC-AUC, and Micro-averaged ROC-AUC
3. Multi-class Brier Score (probability calibration metric)
4. Class-wise accuracy and sample distribution
5. Saves structured results to reports/roc_evaluation_<model>_<split>.json

Uses secure model loading (weights_only=True) and pure NumPy calculations
so it runs without requiring external heavy packages.
"""
import argparse
import json
import os
import sys
import yaml
import numpy as np
from PIL import Image

# Protection against PIL decompression bombs
Image.MAX_IMAGE_PIXELS = 10_000_000



def compute_binary_roc(y_true_binary: np.ndarray, y_score: np.ndarray):
    """Computes FPR, TPR, and AUC for a binary indicator vector and score array."""
    desc_score_indices = np.argsort(y_score)[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true_binary[desc_score_indices]

    distinct_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_indices, y_true.size - 1]

    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    # Add (0, 0) point
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    if tps[-1] <= 0:
        tpr = np.zeros_like(tps, dtype=np.float64)
    else:
        tpr = tps / tps[-1]

    if fps[-1] <= 0:
        fpr = np.zeros_like(fps, dtype=np.float64)
    else:
        fpr = fps / fps[-1]

    # Trapezoidal rule for ROC-AUC (supports NumPy 2.0+ and 1.x)
    trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(trapezoid(tpr, fpr))
    return fpr, tpr, auc



def evaluate_model(model, loader, device, class_names):
    import torch
    import torch.nn.functional as F

    model.eval()
    all_targets = []
    all_probs = []
    is_cuda = (device.type == "cuda")

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=is_cuda)
            with torch.amp.autocast(device_type=device.type, enabled=is_cuda):
                logits = model(images)
                probs = F.softmax(logits, dim=1)

            all_targets.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_prob = np.array(all_probs)
    num_classes = len(class_names)
    n_samples = len(y_true)

    if n_samples == 0:
        return {
            "total_samples": 0,
            "accuracy": 1.0 if num_classes == 1 else 0.0,
            "macro_f1": 1.0 if num_classes == 1 else 0.0,
            "weighted_f1": 1.0 if num_classes == 1 else 0.0,
            "macro_roc_auc": 1.0 if num_classes == 1 else 0.0,
            "micro_roc_auc": 1.0 if num_classes == 1 else 0.0,
            "brier_score": 0.0,
            "classes": {c: {"samples": 0, "roc_auc": None} for c in class_names},
        }

    # 1. Overall Accuracy
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(np.mean(y_pred == y_true))

    # 1b. Macro and Weighted F1, Precision, Recall using pure NumPy
    precisions, recalls, f1s, class_weights = [], [], [], []
    for c_idx in range(num_classes):
        tp = float(np.sum((y_pred == c_idx) & (y_true == c_idx)))
        fp = float(np.sum((y_pred == c_idx) & (y_true != c_idx)))
        fn = float(np.sum((y_pred != c_idx) & (y_true == c_idx)))
        n_c = float(np.sum(y_true == c_idx))
        class_weights.append(n_c)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1_c)

    macro_prec = float(np.mean(precisions)) if precisions else 0.0
    macro_rec = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    total_weight = sum(class_weights)
    if total_weight > 0:
        w_f1 = float(sum(f * w for f, w in zip(f1s, class_weights)) / total_weight)
        w_prec = float(sum(p * w for p, w in zip(precisions, class_weights)) / total_weight)
        w_rec = float(sum(r * w for r, w in zip(recalls, class_weights)) / total_weight)
    else:
        w_f1, w_prec, w_rec = 0.0, 0.0, 0.0

    # 2. Brier Score: 1/N * sum((prob - one_hot)^2)
    one_hot = np.zeros((n_samples, num_classes))
    one_hot[np.arange(n_samples), y_true] = 1.0
    brier_score = float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))

    # 3. Class-wise One-vs-Rest ROC
    roc_results = {}
    class_aucs = []
    for c_idx, c_name in enumerate(class_names):
        binary_true = (y_true == c_idx).astype(int)
        c_prob = y_prob[:, c_idx]
        class_samples = int(np.sum(binary_true))

        if class_samples > 0 and class_samples < n_samples:
            fpr, tpr, auc = compute_binary_roc(binary_true, c_prob)
            class_aucs.append(auc)

            # Subsample ROC curve to at most 50 points for compact JSON reporting
            step = max(1, len(fpr) // 50)
            sampled_fpr = [round(float(v), 4) for v in fpr[::step]]
            sampled_tpr = [round(float(v), 4) for v in tpr[::step]]
            if sampled_fpr[-1] != round(float(fpr[-1]), 4):
                sampled_fpr.append(round(float(fpr[-1]), 4))
                sampled_tpr.append(round(float(tpr[-1]), 4))

            roc_results[c_name] = {
                "samples": class_samples,
                "roc_auc": round(auc, 4),
                "curve_points": {
                    "fpr": sampled_fpr,
                    "tpr": sampled_tpr,
                }
            }
        else:
            roc_results[c_name] = {
                "samples": class_samples,
                "roc_auc": 1.0 if num_classes == 1 else None,
                "note": "Single class or uniform split"
            }

    # 4. Macro and Micro ROC-AUC
    macro_auc = float(np.mean(class_aucs)) if class_aucs else (1.0 if num_classes == 1 else 0.0)

    if num_classes > 1:
        micro_true = one_hot.ravel()
        micro_prob = y_prob.ravel()
        _, _, micro_auc = compute_binary_roc(micro_true, micro_prob)
    else:
        micro_auc = 1.0

    return {
        "total_samples": n_samples,
        "accuracy": round(acc, 4),
        "macro_f1": round(float(macro_f1), 4),
        "macro_precision": round(float(macro_prec), 4),
        "macro_recall": round(float(macro_rec), 4),
        "weighted_f1": round(float(w_f1), 4),
        "macro_roc_auc": round(macro_auc, 4),
        "micro_roc_auc": round(micro_auc, 4),
        "brier_score": round(brier_score, 4),
        "classes": roc_results,
    }


def main():
    import timm
    import torch
    from torch.utils.data import DataLoader

    # Add project root to sys.path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from training.dataset import ManifestDataset
    from training.utils import build_transforms, setup_gpu

    parser = argparse.ArgumentParser(description="Evaluate plant disease model and generate ROC curves")
    parser.add_argument("--type", choices=["crop", "disease", "all"], default="all", help="Model type to evaluate")
    parser.add_argument("--crop", default=None, help="Crop name if evaluating disease classifier (e.g. Tomato)")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test", help="Dataset split")
    parser.add_argument("--config", default="config/training_config.yaml")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights", default=None, help="Explicit path to best.pt checkpoint")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = setup_gpu(device_name="cuda", enable_tf32=False, benchmark=False)
    _, eval_tf = build_transforms(cfg["img_size"])
    os.makedirs("reports", exist_ok=True)

    def evaluate_target(model_name, model_dir, label_col, filter_crop, model_tag, weights_path=None):
        class_idx_path = os.path.join(model_dir, "class_to_idx.json")
        if not os.path.isfile(class_idx_path):
            return None
        with open(class_idx_path) as f:
            class_to_idx = json.load(f)
        ordered_classes = sorted(class_to_idx, key=class_to_idx.get)
        weights_file = weights_path or os.path.join(model_dir, "best.pt")
        if not os.path.isfile(weights_file):
            return None

        manifest_file = cfg["crop_classifier"]["manifest"]
        dataset = ManifestDataset(
            manifest_file,
            split=args.split,
            label_col=label_col,
            crop=filter_crop,
            transform=eval_tf,
            class_to_idx=class_to_idx,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

        print(f"\nEvaluating {model_tag} on split '{args.split}' ({len(dataset)} samples)...")
        model = timm.create_model(model_name, pretrained=False, num_classes=len(ordered_classes))
        state_dict = torch.load(weights_file, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)

        metrics = evaluate_model(model, loader, device, ordered_classes)
        metrics["model_tag"] = model_tag
        metrics["model_name"] = model_name
        metrics["split"] = args.split
        metrics["checkpoint"] = weights_file

        out_path = f"reports/roc_eval_{model_tag}_{args.split}.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)

        return metrics

    if args.type == "crop":
        targets = [("crop", cfg["crop_classifier"]["model_name"], cfg["crop_classifier"]["output_dir"], "crop", None, "crop_classifier")]
    elif args.type == "disease":
        if not args.crop:
            parser.error("--crop is required when evaluating a specific disease classifier")
        m_dir = os.path.join(cfg["disease_classifier"]["output_dir"], args.crop)
        targets = [("disease", cfg["disease_classifier"]["model_name"], m_dir, "category", args.crop, f"disease_{args.crop}")]
    else:
        # Evaluate All Models (Stage 1 + All Stage 2 Disease Models)
        targets = [("crop", cfg["crop_classifier"]["model_name"], cfg["crop_classifier"]["output_dir"], "crop", None, "crop_classifier")]
        d_root = cfg["disease_classifier"]["output_dir"]
        if os.path.isdir(d_root):
            for crop_dir_name in sorted(os.listdir(d_root)):
                crop_path = os.path.join(d_root, crop_dir_name)
                if os.path.isdir(crop_path):
                    targets.append(("disease", cfg["disease_classifier"]["model_name"], crop_path, "category", crop_dir_name, f"disease_{crop_dir_name}"))

    all_results = {}
    for target in targets:
        _, m_name, m_dir, l_col, f_crop, m_tag = target
        res = evaluate_target(m_name, m_dir, l_col, f_crop, m_tag, weights_path=args.weights if len(targets) == 1 else None)
        if res:
            all_results[m_tag] = res

    # Master Summary Report
    print("\n" + "=" * 90)
    print(f"🏆 MASTER MODEL EVALUATION BENCHMARK (Split: {args.split.upper()})")
    print("=" * 90)
    print(f"{'Model / Crop':26s} | {'Classes':7s} | {'Samples':7s} | {'Accuracy':9s} | {'Macro F1':9s} | {'ROC-AUC':9s} | {'Brier':7s}")
    print("-" * 90)
    for tag, res in all_results.items():
        n_classes = len(res.get("classes", {}))
        auc_str = f"{res['macro_roc_auc']:.4f}" if res.get('macro_roc_auc') is not None else "1.0000"
        print(f"{tag:26s} | {n_classes:7d} | {res['total_samples']:7d} | {res['accuracy']*100:8.2f}% | {res['macro_f1']:.4f}   | {auc_str:9s} | {res['brier_score']:.4f}")
    print("=" * 90)

    summary_file = f"reports/evaluation_summary_{args.split}.json"
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"✅ Consolidated evaluation saved to: {summary_file}")


if __name__ == "__main__":
    main()
