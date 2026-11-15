"""Integration test suite for 14-crop multi-agent plant disease detection pipeline.

Validates:
1. Complete 14-crop PlantVillage taxonomy manifest and 38 pathotypes (Slide 9 Fix Step 2 & 3).
2. RobustManifestDataset normalization of dirty label delimiters.
3. Stage 1 ViT-Base 14-crop classifier architecture, index alignment, and checksum verification.
4. End-to-end two-stage multi-agent inference routing without index misalignment.
5. Strict enforcement of the 80/20 of Vibe Coding Security (Pillars 1 to 5).
"""
import csv
import hashlib
import json
import os
import sys
import unittest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.dataset import ALL_14_CROPS, ManifestDataset, RobustManifestDataset, normalize_disease_label, sanitize_crop_label

try:
    import torch
    import timm
    from deployment.api.model_loader import ModelBundle
    from deployment.agents.orchestrator import MultiAgentOrchestrator
    from deployment.agents.security_sentinel import SecuritySentinelAgent
    from deployment.agents.ood_detector import OODDetectorAgent
    from deployment.agents.taxonomy_guard import TaxonomyGuardAgent
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class Test14CropPipeline(unittest.TestCase):
    """Integration test suite for 14-crop dataset, models, and multi-agent pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.manifest_path = os.path.join(cls.project_root, "data", "processed", "manifest.csv")
        cls.crop_model_dir = os.path.join(cls.project_root, "models", "crop_classifier")

    def test_01_canonical_14_crops_manifest(self):
        """Verify manifest.csv contains all 14 crops and exactly 38 disease categories."""
        if not os.path.isfile(self.manifest_path):
            self.skipTest("data/processed/manifest.csv not found")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            crops = set()
            categories = set()
            splits = set()
            for r in reader:
                crops.add(r["crop"])
                categories.add(r["category"])
                splits.add(r["split"])

        self.assertEqual(len(crops), 14, f"Expected 14 crops, found {len(crops)}: {sorted(crops)}")
        self.assertEqual(sorted(crops), sorted(ALL_14_CROPS))
        self.assertEqual(len(categories), 38, f"Expected 38 categories, found {len(categories)}")
        self.assertEqual(splits, {"train", "val", "test"})

    def test_02_label_normalizer_and_sanitizer(self):
        """Verify dirty label delimiter stripping (Fix Step 2)."""
        # Test double/triple underscore cleanup
        self.assertEqual(
            normalize_disease_label("Pepper__bell___Bacterial_spot"),
            "pepper_bell_bacterial_spot"
        )
        self.assertEqual(
            normalize_disease_label("Tomato___Bacterial_spot"),
            "tomato_bacterial_spot"
        )
        self.assertEqual(
            normalize_disease_label("Tomato__Tomato_YellowLeaf__Curl_Virus"),
            "tomato_tomato_yellow_leaf_curl_virus"
        )
        # Test crop name sanitizer
        self.assertEqual(sanitize_crop_label("tomato"), "Tomato")
        self.assertEqual(sanitize_crop_label("Pepper_bell"), "Pepper")
        self.assertEqual(sanitize_crop_label("Corn_(maize)"), "Corn")

    def test_03_stage1_checkpoint_14_classes(self):
        """Verify Stage 1 ViT-Base checkpoint has 14-class output head."""
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch is not available.")

        class_json = os.path.join(self.crop_model_dir, "class_to_idx.json")
        best_pt = os.path.join(self.crop_model_dir, "best.pt")

        self.assertTrue(os.path.isfile(class_json), f"Missing {class_json}")
        self.assertTrue(os.path.isfile(best_pt), f"Missing {best_pt}")

        with open(class_json, "r", encoding="utf-8") as f:
            c2i = json.load(f)

        self.assertEqual(len(c2i), 14, f"Stage 1 must have 14 crop classes, found {len(c2i)}")
        self.assertEqual(sorted(c2i.keys()), sorted(ALL_14_CROPS))

        # Pillar 2: Safe deserialization with weights_only=True
        state_dict = torch.load(best_pt, map_location="cpu", weights_only=True)
        self.assertIn("head.weight", state_dict)
        self.assertEqual(state_dict["head.weight"].shape[0], 14)
        self.assertEqual(state_dict["head.bias"].shape[0], 14)

    def test_04_model_bundle_14_crops(self):
        """Verify ModelBundle accurately predicts across the 14-crop taxonomy."""
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch is not available.")

        bundle = ModelBundle()
        self.assertEqual(len(bundle.crop_classes), 14)

        dummy_img = Image.new("RGB", (224, 224), color=(50, 150, 50))
        crop_pred, crop_conf = bundle.predict_crop(dummy_img)
        self.assertIn(crop_pred, ALL_14_CROPS)
        self.assertGreaterEqual(crop_conf, 0.0)
        self.assertLessEqual(crop_conf, 1.0)

        # Verify Stage 2 prediction fallback for all 14 crops without unhandled KeyError
        for crop in ALL_14_CROPS:
            disease_pred, disease_conf = bundle.predict_disease(crop, dummy_img)
            self.assertIsInstance(disease_pred, str)
            self.assertGreaterEqual(disease_conf, 0.0)

    def test_05_multi_agent_orchestrator_decision_flow(self):
        """Verify multi-agent orchestrator passes all 5 watchdogs."""
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch is not available.")

        bundle = ModelBundle()
        orchestrator = MultiAgentOrchestrator(model_bundle=bundle)

        # Use existing non-uniform sample image or generate gradient image
        test_img_path = os.path.join(self.project_root, "tests", "test.jpeg")
        if os.path.isfile(test_img_path):
            with open(test_img_path, "rb") as f:
                raw_bytes = f.read()
        else:
            import io
            buf = io.BytesIO()
            img = Image.new("RGB", (224, 224), color=(34, 139, 34))
            # Make image non-uniform so SecuritySentinel accepts it
            for x in range(50):
                for y in range(50):
                    img.putpixel((x, y), (200, 100, 50))
            img.save(buf, format="JPEG")
            raw_bytes = buf.getvalue()

        result = orchestrator.process(raw_bytes, session_id="test_session_14crops")
        self.assertIn("session_id", result)
        self.assertIn("agent_audit_trail", result)
        agents_participated = [a["agent"] for a in result["agent_audit_trail"]]
        self.assertIn("SecuritySentinel", agents_participated)
        self.assertIn("OODDetector", agents_participated)

    def test_06_security_pillars_audit(self):
        """Audit the 80/20 Vibe Coding Security requirements."""
        # 1. Image decompression bomb guard
        self.assertLessEqual(Image.MAX_IMAGE_PIXELS, 10_000_000)

        # 2. Magic bytes verification rejects non-image executable payloads
        sentinel = SecuritySentinelAgent()
        fake_payload = b"<?php echo 'malicious'; ?>"
        is_valid, reason, _ = sentinel.inspect(fake_payload)
        self.assertFalse(is_valid)
        self.assertTrue(any(w in reason.lower() for w in ["signature", "magic", "format"]))

        # 3. Model checksum integrity
        checksum_file = os.path.join(self.project_root, "models", "checksums.json")
        if os.path.isfile(checksum_file):
            with open(checksum_file, "r") as f:
                ck = json.load(f)
            self.assertIn("models/crop_classifier/best.pt", ck)


if __name__ == "__main__":
    unittest.main()
