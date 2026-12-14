"""
Unit tests for IntakeAgent and PatientSimulator
"""

import unittest
import pandas as pd
from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.agent import IntakeAgent, PatientSimulator


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = DDXPlusDecoder(
            evidences_path="data/raw/release_evidences.json",
            conditions_path="data/raw/release_conditions.json",
        )
        cls.engine = DiagnosticEngine(
            decoder=cls.decoder,
            model_path="models/diagnostic_model.joblib",
        )
        cls.agent = IntakeAgent(engine=cls.engine, decoder=cls.decoder)

        # Load Patient 0 from the 10k dataset
        df = pd.read_csv("data/processed/ddxplus_train_10k.csv")
        cls.sample_patient = df.iloc[0]

    def test_patient_simulator(self):
        sim = PatientSimulator(self.sample_patient, decoder=self.decoder)
        self.assertEqual(sim.pathology, "Allergic sinusitis")
        self.assertEqual(sim.age, 49)
        self.assertEqual(sim.sex, "M")

        # Initial evidence should be present
        ans_init = sim.answer_question("E_169")
        self.assertTrue(ans_init["is_present"])
        self.assertEqual(ans_init["answer_text"], "Yes")

        # Random irrelevant symptom should be absent
        ans_absent = sim.answer_question("E_9999")
        self.assertFalse(ans_absent["is_present"])
        self.assertEqual(ans_absent["answer_text"], "No")

    def test_question_selection_information_gain(self):
        # Starting with initial evidence E_169
        confirmed = ["E_169"]
        neg_codes = set()
        asked = {"E_169"}
        q = self.agent.select_next_question(
            confirmed_tokens=confirmed,
            neg_codes=neg_codes,
            age=49,
            sex="M",
            asked_codes=asked,
        )
        self.assertIsNotNone(q)
        self.assertIn("code", q)
        self.assertIn("question_en", q)
        self.assertNotIn(q["code"], asked)
        self.assertGreaterEqual(q["expected_info_gain"], 0.0)

    def test_run_intake_simulation(self):
        sim = PatientSimulator(self.sample_patient, decoder=self.decoder)
        summary = self.agent.run_intake(
            patient_sim=sim,
            confidence_threshold=0.80,
            max_turns=6,
            verbose=False,
        )

        self.assertIn("predicted_pathology", summary)
        self.assertIn("prediction_confidence", summary)
        self.assertIn("total_turns", summary)
        self.assertLessEqual(summary["total_turns"], 6)
        self.assertTrue(len(summary["conversation_turns"]) > 0)

        # Check triage report generation
        report = self.agent.generate_triage_report(summary)
        self.assertIn("CLINICAL INTAKE & TRIAGE REPORT", report)
        self.assertIn("Suspected Condition", report)


if __name__ == "__main__":
    unittest.main()
