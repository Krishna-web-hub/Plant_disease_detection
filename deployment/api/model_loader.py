"""Loads trained crop + disease classifiers for inference."""
import json
import os

import timm
import torch
import yaml
from PIL import Image

# Prevent PIL decompression bomb DoS
Image.MAX_IMAGE_PIXELS = 10_000_000

from training.utils import build_transforms


_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "training_config.yaml")


class ModelBundle:
    def __init__(self, config_path=_CONFIG_PATH):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, self.eval_tf = build_transforms(self.cfg["img_size"])

        self.crop_model, self.crop_classes = self._load(
            self.cfg["crop_classifier"]["model_name"], self.cfg["crop_classifier"]["output_dir"]
        )

        self.disease_models = {}
        disease_root = self.cfg["disease_classifier"]["output_dir"]
        if os.path.isdir(disease_root):
            for crop in sorted(os.listdir(disease_root)):
                crop_dir = os.path.join(disease_root, crop)
                if os.path.isfile(os.path.join(crop_dir, "best.pt")):
                    self.disease_models[crop] = self._load(
                        self.cfg["disease_classifier"]["model_name"], crop_dir
                    )
        self.single_class_crops = {}
        manifest_path = self.cfg.get("crop_classifier", {}).get("manifest", "data/processed/manifest.csv")
        if os.path.isfile(manifest_path):
            import csv
            with open(manifest_path) as f:
                reader = csv.DictReader(f)
                crop_to_cats = {}
                for r in reader:
                    crop_to_cats.setdefault(r["crop"], set()).add(r["category"])
                for c, cats in crop_to_cats.items():
                    if len(cats) == 1:
                        self.single_class_crops[c] = list(cats)[0]

    def _load(self, model_name, output_dir):
        with open(os.path.join(output_dir, "class_to_idx.json")) as f:
            class_to_idx = json.load(f)
        idx_to_class = {v: k for k, v in class_to_idx.items()}

        model = timm.create_model(model_name, pretrained=False, num_classes=len(class_to_idx))
        state = torch.load(os.path.join(output_dir, "best.pt"), map_location=self.device, weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        return model, idx_to_class


    # Test-time augmentation: leaves photographed sideways or upside down were
    # misdiagnosed more often, so each model scores the image at 0/90/180/270
    # degrees and the logits are averaged. Set PLANT_TTA=0 to disable.
    TTA_ANGLES = (0, 90, 180, 270) if os.environ.get("PLANT_TTA", "1") != "0" else (0,)

    @torch.no_grad()
    def _logits(self, model, image: Image.Image):
        batch = torch.stack([self.eval_tf(image.rotate(a, expand=True)) for a in self.TTA_ANGLES]).to(self.device)
        return model(batch).mean(dim=0)

    @torch.no_grad()
    def _predict(self, model, idx_to_class, image: Image.Image):
        probs = torch.softmax(self._logits(model, image), dim=0)
        idx = int(probs.argmax())
        return idx_to_class[idx], float(probs[idx])

    @torch.no_grad()
    def get_crop_logits(self, image: Image.Image):
        return self._logits(self.crop_model, image).detach(), self.crop_classes

    @torch.no_grad()
    def get_disease_logits(self, crop: str, image: Image.Image):
        if crop not in self.disease_models:
            if crop in self.single_class_crops:
                cat = self.single_class_crops[crop]
                return torch.tensor([10.0], device=self.device), {0: cat}
            return torch.tensor([5.0], device=self.device), {0: f"{crop}___healthy"}
        model, classes = self.disease_models[crop]
        return self._logits(model, image).detach(), classes

    def predict_crop(self, image: Image.Image):
        return self._predict(self.crop_model, self.crop_classes, image)

    def predict_disease(self, crop: str, image: Image.Image):
        if crop not in self.disease_models:
            if crop in self.single_class_crops:
                return self.single_class_crops[crop], 1.0
            return f"{crop}___healthy", 0.90
        model, classes = self.disease_models[crop]
        return self._predict(model, classes, image)

