"""
Regression checks for blood cell detection and clinical report interpretation.
Run with: python -m unittest tests/test_hematology.py
"""

import os
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.cell_detector import detect_and_count_cells
from backend.assistant_engine import interpret_report, get_assistant_response


class TestHematologyPipeline(unittest.TestCase):
    def test_blank_slide_returns_zero_counts(self):
        blank = np.full((480, 640, 3), 235, dtype=np.uint8)
        annotated, counts = detect_and_count_cells(blank)
        self.assertEqual(annotated.shape, blank.shape)
        self.assertEqual(counts, {"RBC": 0, "WBC": 0, "Platelets": 0})

    def test_synthetic_smear_detects_rbc_wbc_platelets_without_double_count(self):
        smear = np.full((480, 640, 3), (225, 220, 240), dtype=np.uint8)
        # 12 pinkish-red RBCs
        for i in range(4):
            for j in range(3):
                cv2.circle(smear, (80 + i * 140, 90 + j * 130), 24, (90, 90, 210), -1)
        # 2 large purple WBC nuclei
        cv2.circle(smear, (200, 250), 28, (190, 60, 150), -1)
        cv2.circle(smear, (460, 180), 26, (185, 55, 145), -1)
        # 3 small purple platelets
        cv2.circle(smear, (150, 150), 6, (190, 60, 150), -1)
        cv2.circle(smear, (350, 320), 7, (190, 60, 150), -1)
        cv2.circle(smear, (520, 360), 6, (190, 60, 150), -1)

        annotated, counts = detect_and_count_cells(smear)
        self.assertEqual(annotated.shape, smear.shape)
        self.assertEqual(counts, {"RBC": 12, "WBC": 2, "Platelets": 3})

    def test_interpret_report_flags_abnormal_values(self):
        report = {
            "patient_name": "Test Patient",
            "blood_group": "O+",
            "counts": {"RBC": 6, "WBC": 8, "Platelets": 3},
            "lab_results": {"pt": "15.0s", "rbs": "210 mg/dL", "hba1c": "6.8%"},
            "analysis": "Possible Anemia (Low RBC Count Detected)"
        }
        info = interpret_report(report)
        self.assertTrue(info["has_report"])
        self.assertTrue(info["has_abnormalities"])
        flagged_params = {f["parameter"] for f in info["flags"]}
        self.assertIn("RBC (Red Blood Cells)", flagged_params)
        self.assertIn("WBC (White Blood Cells)", flagged_params)
        self.assertIn("PT (Prothrombin Time)", flagged_params)
        self.assertIn("RBS (Random Blood Sugar)", flagged_params)
        self.assertIn("HbA1C", flagged_params)

    def test_assistant_rule_based_summary(self):
        report = {
            "patient_name": "Test Patient",
            "blood_group": "A+",
            "counts": {"RBC": 14, "WBC": 2, "Platelets": 4},
            "lab_results": {"pt": "12.0s"},
            "analysis": "Normal"
        }
        reply = get_assistant_response("Summarize my report", report=report)
        self.assertIn("Test Patient", reply["text"])
        self.assertTrue(reply["has_report"])


if __name__ == "__main__":
    unittest.main()
