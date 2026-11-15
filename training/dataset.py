import csv
import re
from typing import Dict, List, Optional, Tuple, Set

from PIL import Image
from torch.utils.data import Dataset

# Prevent PIL decompression bomb DoS attacks (Security Pillar 3)
Image.MAX_IMAGE_PIXELS = 10_000_000

# Canonical 14 PlantVillage Crops
ALL_14_CROPS = [
    "Apple", "Blueberry", "Cherry", "Corn", "Grape",
    "Orange", "Peach", "Pepper", "Potato", "Raspberry",
    "Soybean", "Squash", "Strawberry", "Tomato"
]


def normalize_disease_label(s: str) -> str:
    """Normalizes label strings across manifest and model variants (Fix Step 2).
    
    Strips duplicate underscores, standardizes casing variants like yellowleaf,
    and strips leading/trailing delimiter artifacts.
    """
    if not s:
        return ""
    s = s.lower().replace("yellowleaf", "yellow_leaf")
    return re.sub(r"[-_\s]+", "_", s).strip("_")


def sanitize_crop_label(s: str) -> str:
    """Sanitizes and maps raw crop string to canonical 14-crop taxonomy."""
    if not s:
        return ""
    cleaned = s.strip()
    # Check direct match (case-insensitive)
    for c in ALL_14_CROPS:
        if c.lower() == cleaned.lower():
            return c
        if cleaned.lower().startswith(c.lower()):
            return c
    return cleaned


class ManifestDataset(Dataset):
    """Reads data/processed/manifest.csv and serves (image, label) pairs.

    class_to_idx is built from the train split and must be passed explicitly
    when constructing val/test datasets, so label indices stay consistent
    across splits.
    """

    def __init__(self, manifest_path, split, label_col, crop=None, transform=None, class_to_idx=None, allowed_crops=None):
        self.transform = transform
        self.split = split
        self.label_col = label_col

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [
                r for r in reader
                if r["split"] == split
                and (crop is None or r["crop"] == crop)
                and (allowed_crops is None or r["crop"] in allowed_crops)
            ]

        if class_to_idx is None:
            labels = sorted({r[label_col] for r in rows})
            class_to_idx = {c: i for i, c in enumerate(labels)}
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}

        # Build normalized lookup for robust matching (Fix Step 2)
        norm_map = {normalize_disease_label(k): v for k, v in self.class_to_idx.items()}
        
        self.samples = []
        for r in rows:
            val = r[label_col]
            if val in self.class_to_idx:
                self.samples.append((r["filepath"], self.class_to_idx[val]))
            elif normalize_disease_label(val) in norm_map:
                mapped_idx = norm_map[normalize_disease_label(val)]
                self.samples.append((r["filepath"], mapped_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            # Defensive fallback for corrupt or non-image files (Security Pillar 3)
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))
        if self.transform:
            image = self.transform(image)
        return image, label


class RobustManifestDataset(Dataset):
    """Hardened Manifest dataset with label normalizer, return_path support, and defensive image loading.
    
    Direct implementation of Slide 9 Fix Step 2 for 100% label consistency.
    """

    def __init__(
        self,
        manifest_file: str,
        split: str = "test",
        label_col: str = "crop",
        crop: Optional[str] = None,
        allowed_crops: Optional[List[str]] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        transform=None,
        return_path: bool = False,
    ):
        self.transform = transform
        self.return_path = return_path
        self.split = split
        self.label_col = label_col

        with open(manifest_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [
                r for r in reader
                if r.get("split") == split
                and (crop is None or r.get("crop") == crop)
                and (allowed_crops is None or r.get("crop") in allowed_crops)
            ]

        if class_to_idx is None:
            unique_labels = sorted({r[label_col] for r in rows})
            class_to_idx = {l: i for i, l in enumerate(unique_labels)}
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}

        norm_map = {normalize_disease_label(k): v for k, v in self.class_to_idx.items()}
        self.samples = []
        for r in rows:
            label_val = r.get(label_col)
            if label_val in self.class_to_idx:
                self.samples.append((r["filepath"], self.class_to_idx[label_val], label_val))
            elif label_val and normalize_disease_label(label_val) in norm_map:
                mapped_idx = norm_map[normalize_disease_label(label_val)]
                self.samples.append((r["filepath"], mapped_idx, self.idx_to_class.get(mapped_idx, label_val)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_idx, label_name = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))
        if self.transform:
            image = self.transform(image)
        if self.return_path:
            return image, label_idx, path
        return image, label_idx

