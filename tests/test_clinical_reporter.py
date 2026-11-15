"""Tests for ClinicalReporterAgent and /diagnose/report endpoint.

Validates:
1. Generation of 3-pillar structured reports (Screening, Diagnosis, Cure).
2. Adherence to 80/20 Vibe Coding Security (magic bytes, size check, decompression guard).
3. Grounding of organic remedies, chemical treatments, and safety advisories.
4. FastAPI endpoint /diagnose/report contract compatibility with mobile app.
"""
import io
import json
import os
import sys
import unittest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from deployment.agents.clinical_reporter import ClinicalReporterAgent
from deployment.api.app import app, load_models


class TestClinicalReporter(unittest.TestCase):
    """Test suite for ClinicalReporterAgent."""

    def setUp(self):
        self.reporter = ClinicalReporterAgent()

    def test_01_healthy_apple_report_generation(self):
        """Test report structure for a healthy crop specimen."""
        orchestrator_output = {
            "crop": "Apple",
            "disease": "healthy",
            "confidence": 0.965,
            "calibrated_confidence": 0.965,
            "latency_ms": 42.1,
            "is_in_domain": True,
            "treatment": {
                "organic": ["Maintain regular irrigation schedule", "Ensure balanced soil nitrogen"],
                "chemical": [],
                "safety_notes": "Wear standard protective eyewear and gardening gloves.",
                "prevention": ["Prune dead branches before winter", "Monitor foliar canopy for changes"],
            },
            "agent_audit_trail": [
                {"agent": "SecuritySentinel", "status": "PASSED"},
                {"agent": "OODDetector", "status": "PASSED", "metrics": {"free_energy": -4.8, "overfit_flag": False}},
                {"agent": "TaxonomyGuard", "status": "PASSED", "verdict": "Biologically compatible host-pathogen pair."},
                {"agent": "BotanicalCritic", "status": "PASSED", "verdict": "Verified healthy morphology."},
            ],
            "session_id": "test_session_apple",
        }

        report = self.reporter.generate_report(
            orchestrator_output=orchestrator_output,
            image_metadata={"width": 256, "height": 256, "format": "JPEG", "file_size_bytes": 48200},
        )

        # Screening assertions
        self.assertEqual(report["screening"]["status"], "PASSED")
        self.assertTrue(report["screening"]["security_checks"]["magic_bytes_verified"])
        self.assertTrue(report["screening"]["domain_screening"]["is_in_domain"])

        # Diagnosis assertions
        self.assertEqual(report["diagnosis"]["crop_taxonomy"]["crop_name"], "Apple")
        self.assertIn("Rosaceae", report["diagnosis"]["crop_taxonomy"]["botanical_family"])
        self.assertEqual(report["diagnosis"]["disease_identification"]["primary_disease"], "healthy")
        self.assertEqual(report["diagnosis"]["disease_identification"]["severity_level"], "none")
        self.assertEqual(report["diagnosis"]["calibration"]["calibrated_confidence"], 96.5)
        self.assertEqual(len(report["diagnosis"]["differential_diagnoses"]), 2)

        # Cure assertions
        self.assertEqual(report["cure"]["action_urgency"], "ROUTINE")
        self.assertGreater(len(report["cure"]["prevention_roadmap"]), 0)
        self.assertIn("protective eyewear", report["cure"]["safety_and_ppe"]["ppe_advisory"].lower())

    def test_02_tomato_late_blight_critical_report(self):
        """Test report structure for critical tomato late blight."""
        orchestrator_output = {
            "crop": "Tomato",
            "disease": "late_blight",
            "confidence": 0.912,
            "calibrated_confidence": 0.912,
            "latency_ms": 38.5,
            "is_in_domain": True,
            "treatment": {
                "organic": ["Copper sulfate spray", "Remove infected foliage"],
                "chemical": ["Chlorothalonil fungicide", "Mancozeb application"],
                "safety_notes": "Wear nitrile gloves, safety goggles, and respirator mask when handling fungicides.",
                "prevention": ["Avoid overhead irrigation", "Ensure 3-year crop rotation away from Solanaceae"],
            },
            "agent_audit_trail": [
                {"agent": "SecuritySentinel", "status": "PASSED"},
                {"agent": "OODDetector", "status": "PASSED", "metrics": {"free_energy": -5.1, "overfit_flag": False}},
                {"agent": "TaxonomyGuard", "status": "PASSED", "verdict": "Biologically compatible host-pathogen pair."},
                {"agent": "BotanicalCritic", "status": "PASSED", "verdict": "Phytophthora infestans verified pathogen on Solanum lycopersicum."},
            ],
            "session_id": "test_session_tomato",
        }

        report = self.reporter.generate_report(
            orchestrator_output=orchestrator_output,
            image_metadata={"width": 512, "height": 512, "format": "PNG", "file_size_bytes": 125000},
        )

        self.assertEqual(report["diagnosis"]["disease_identification"]["severity_level"], "moderate")
        self.assertEqual(report["cure"]["action_urgency"], "HIGH PRIORITY")
        self.assertGreater(len(report["cure"]["organic_remedies"]), 0)
        self.assertGreater(len(report["cure"]["chemical_treatments"]), 0)
        self.assertIn("nitrile gloves", report["cure"]["safety_and_ppe"]["ppe_advisory"].lower())

    def test_03_fastapi_report_endpoint(self):
        """Test POST /diagnose/report with valid synthetic leaf image."""
        try:
            from starlette.testclient import TestClient
        except ImportError:
            self.skipTest("Starlette test client not available")

        # Explicitly initialize models
        load_models()

        with TestClient(app) as client:
            # Create valid synthetic RGB image with leaf-like variation
            img = Image.new("RGB", (128, 128), color=(40, 140, 45))
            for x in range(30, 90):
                for y in range(30, 90):
                    img.putpixel((x, y), (110, 70, 30))  # necrotic lesion spot

            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            buf.seek(0)

            response = client.post(
                "/diagnose/report",
                files={"file": ("leaf.jpg", buf, "image/jpeg")},
                data={"session_id": "mobile_test_session"},
            )

            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()

            self.assertIn("screening", payload)
            self.assertIn("diagnosis", payload)
            self.assertIn("cure", payload)
            self.assertIn("summary", payload)

            self.assertTrue(payload["screening"]["security_checks"]["magic_bytes_verified"])
            self.assertEqual(payload["screening"]["security_checks"]["decompression_bomb_guard"], "PASSED (Under 10MP ceiling)")


if __name__ == "__main__":
    unittest.main()
