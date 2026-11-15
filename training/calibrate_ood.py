"""Calibrate the OOD detector thresholds for the deployed Stage 1 crop classifier.

The OODDetectorAgent flags an image when its free energy is high AND its max logit
is weak, or when the raw softmax is >= 0.80 but either check fails. The thresholds
must match the checkpoint: a 14-crop model trained with label smoothing produces
much smaller logits than the original 3-crop model the defaults were tuned for.

This script scores a random sample of in-domain validation images and searches
for the energy / max-logit thresholds that accept the target fraction of them.

Usage (from the project root):
    python training/calibrate_ood.py --n 600 --accept 0.95
"""
import argparse
import csv
import json
import math
import os
import random
import sys

sys.path.insert(0, os.getcwd())

from PIL import Image  # noqa: E402

from deployment.agents.ood_detector import OODDetectorAgent  # noqa: E402
from deployment.api.model_loader import ModelBundle  # noqa: E402


def flagged(energy, max_logit, raw_conf, scaled_e_thr, l_thr):
    high_e = energy > scaled_e_thr
    weak_l = max_logit < l_thr
    return (high_e and weak_l) or (raw_conf >= 0.80 and (high_e or weak_l))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--accept", type=float, default=0.95, help="target in-domain acceptance rate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/ood_calibration.json")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.manifest)) if r["split"] == args.split]
    random.seed(args.seed)
    rows = random.sample(rows, min(args.n, len(rows)))

    bundle = ModelBundle()
    scorer = OODDetectorAgent()
    scores = []
    for i, r in enumerate(rows, 1):
        logits, classes = bundle.get_crop_logits(Image.open(r["filepath"]).convert("RGB"))
        ev = scorer.evaluate(logits, classes)
        scores.append((ev["free_energy"], ev["max_logit"], ev["raw_confidence"], ev["predicted_class"] == r["crop"]))
        if i % 100 == 0:
            print(f"scored {i}/{len(rows)}", flush=True)

    num_classes = len(bundle.crop_classes)
    scale = math.log(num_classes / 3.0) if num_classes > 3 else 0.0
    energies = sorted(s[0] for s in scores)
    logits_ = sorted(s[1] for s in scores)

    def acceptance(e_thr, l_thr):
        return sum(not flagged(e, l, c, e_thr, l_thr) for e, l, c, _ in scores) / len(scores)

    # Use the same quantile q for both thresholds and pick the LARGEST q (strictest
    # thresholds, best OOD rejection) whose rule still accepts the target fraction.
    best = None
    for k in range(1, 500):
        q = k / 1000.0
        e_thr = energies[int((1 - q) * (len(energies) - 1))]  # accept energies below the (1-q) quantile
        l_thr = logits_[int(q * (len(logits_) - 1))]          # accept logits above the q quantile
        acc = acceptance(e_thr, l_thr)
        if acc >= args.accept:
            best = (q, e_thr, l_thr, acc)
        else:
            break
    if best is None:
        sys.exit("No threshold pair reached the target acceptance rate.")

    q, e_thr, l_thr, acc = best
    result = {
        "checkpoint_classes": num_classes,
        "split": args.split,
        "n_images": len(scores),
        "target_acceptance": args.accept,
        "achieved_acceptance": round(acc, 4),
        "quantile": q,
        "scaled_energy_threshold": round(e_thr, 4),
        "energy_threshold_param": round(e_thr + scale, 4),  # value to pass to OODDetectorAgent
        "min_max_logit": round(l_thr, 4),
        "stage1_accuracy_on_sample": round(sum(s[3] for s in scores) / len(scores), 4),
        "acceptance_with_old_defaults": round(acceptance(-3.2 - scale, 3.2), 4),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
