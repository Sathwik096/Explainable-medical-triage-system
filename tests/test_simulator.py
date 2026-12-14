"""
Unit tests for Patient Simulator (Step 5)
=========================================
Verifies:
1. Ground truth demographic and clinical attributes are initialized correctly.
2. Binary positive symptoms are confirmed ("Yes").
3. Categorical positive symptoms return specific categorical values ("Yes (...)").
4. Absent symptoms return "No".
5. Unasked symptoms remain unknown in the patient profile (never confused with denials).
6. Complete audit history is preserved in inquiry_history.
"""

import unittest
import pandas as pd

from src.decoder import DDXPlusDecoder
from src.intake_agent import PatientSimulator


class TestPatientSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = DDXPlusDecoder(
            evidences_path="data/raw/release_evidences.json",
            conditions_path="data/raw/release_conditions.json",
        )
        # Synthetic patient profile
        cls.patient_record = {
            "AGE": 52,
            "SEX": "F",
            "PATHOLOGY": "Pneumonia",
            "INITIAL_EVIDENCE": "E_201",
            "EVIDENCES": "['E_201', 'E_91', 'E_53', 'E_54_@_V_161']",
        }
        cls.sim = PatientSimulator(patient_data=cls.patient_record, decoder=cls.decoder)

    def test_initialization(self):
        self.assertEqual(self.sim.age, 52)
        self.assertEqual(self.sim.sex, "F")
        self.assertEqual(self.sim.pathology, "Pneumonia")
        self.assertEqual(self.sim.initial_evidence, "E_201")
        self.assertIn("E_201", self.sim.evidences_set)
        self.assertIn("E_91", self.sim.evidences_set)
        self.assertIn("E_54_@_V_161", self.sim.evidences_set)

    def test_answer_binary_positive(self):
        # Fever E_91 is present in evidences
        ans = self.sim.answer_question("E_91")
        self.assertTrue(ans["is_present"])
        self.assertEqual(ans["question_code"], "E_91")
        self.assertEqual(ans["confirmed_token"], "E_91")
        self.assertEqual(ans["answer_text"], "Yes")

    def test_answer_categorical_positive(self):
        # Pain location E_54 is present with value V_161 (epigastric)
        ans = self.sim.answer_question("E_54")
        self.assertTrue(ans["is_present"])
        self.assertEqual(ans["question_code"], "E_54")
        self.assertEqual(ans["confirmed_token"], "E_54_@_V_161")
        self.assertIsNotNone(ans["value"])
        self.assertTrue(ans["answer_text"].startswith("Yes"))

    def test_answer_absent_symptom(self):
        # Rash E_129 is NOT in this patient's evidences
        ans = self.sim.answer_question("E_129")
        self.assertFalse(ans["is_present"])
        self.assertEqual(ans["question_code"], "E_129")
        self.assertIsNone(ans["confirmed_token"])
        self.assertEqual(ans["answer_text"], "No")

    def test_unqueried_symptoms_remain_unanswered(self):
        # Fresh simulator instance
        sim_fresh = PatientSimulator(patient_data=self.patient_record, decoder=self.decoder)
        # Prior to answering any questions, inquiry_history must be empty
        self.assertEqual(len(sim_fresh.inquiry_history), 0)

        # Inquiring about E_201 only
        sim_fresh.answer_question("E_201")
        self.assertEqual(len(sim_fresh.inquiry_history), 1)

        # Verify that unqueried symptoms (e.g. E_14, E_50) were NEVER recorded or denied
        asked_codes = {entry["question_code"] for entry in sim_fresh.inquiry_history}
        self.assertNotIn("E_14", asked_codes)
        self.assertNotIn("E_50", asked_codes)

    def test_audit_history_preservation(self):
        sim = PatientSimulator(patient_data=self.patient_record, decoder=self.decoder)
        sim.answer_question("E_201")
        sim.answer_question("E_91")
        sim.answer_question("E_14")

        self.assertEqual(len(sim.inquiry_history), 3)
        self.assertEqual(sim.inquiry_history[0]["question_code"], "E_201")
        self.assertEqual(sim.inquiry_history[1]["question_code"], "E_91")
        self.assertEqual(sim.inquiry_history[2]["question_code"], "E_14")
        self.assertFalse(sim.inquiry_history[2]["is_present"])


if __name__ == "__main__":
    unittest.main()

