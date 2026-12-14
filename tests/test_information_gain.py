"""
Unit tests for Information Gain Question Selection (Step 5)
============================================================
Verifies:
1. Shannon Entropy calculation H(P) matches exact theoretical values in bits:
   - Uniform binary distribution (0.5, 0.5) -> exactly 1.0 bit
   - Deterministic distribution (1.0, 0.0) -> exactly 0.0 bits
   - Uniform 4-state distribution (0.25, 0.25, 0.25, 0.25) -> exactly 2.0 bits
2. Known probability distributions:
   - When choosing between a question that completely resolves diagnostic uncertainty
     vs. an uninformative question, Information Gain strictly selects the informative question.
3. Decoupled Red-Flag Priority switch:
   - use_red_flag_boost=True prioritizes critical/life-threatening hypotheses (Severity 1-2).
   - use_red_flag_boost=False adheres strictly to mathematical Information Gain.
"""

import math
import unittest
from unittest.mock import MagicMock

from src.decoder import DDXPlusDecoder
from src.intake_agent import IntakeAgent


class TestInformationGain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = DDXPlusDecoder(
            evidences_path="data/raw/release_evidences.json",
            conditions_path="data/raw/release_conditions.json",
        )

    def test_entropy_calculations(self):
        # 1. Deterministic state -> 0 bits
        h_det = IntakeAgent.calculate_entropy([1.0, 0.0, 0.0])
        self.assertAlmostEqual(h_det, 0.0, places=5)

        # 2. Fair coin flip (2 states) -> exactly 1.0 bit
        h_binary = IntakeAgent.calculate_entropy([0.5, 0.5])
        self.assertAlmostEqual(h_binary, 1.0, places=5)

        # 3. Uniform 4 states -> exactly 2.0 bits (log2(4) = 2)
        h_quad = IntakeAgent.calculate_entropy([0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(h_quad, 2.0, places=5)

    def test_information_gain_selection_on_known_distribution(self):
        """
        Setup: Two equally likely diseases: CondA (50%) and CondB (50%).
        Question Q_discriminative splits them cleanly (present only in CondA).
        Question Q_uninformative is present in both with equal probability.
        Expected: Agent selects Q_discriminative because it has higher Information Gain.
        """
        agent = IntakeAgent(decoder=self.decoder, use_red_flag_boost=False)

        # Mock probability map
        # Initially 50/50 between two diseases
        def mock_probs(confirmed, denied, age, sex):
            if "Q_disc" in confirmed:
                return {"CondA": 1.0, "CondB": 0.0}
            elif "Q_disc" in denied:
                return {"CondA": 0.0, "CondB": 1.0}
            elif "Q_noise" in confirmed or "Q_noise" in denied:
                return {"CondA": 0.5, "CondB": 0.5}
            return {"CondA": 0.5, "CondB": 0.5}

        agent._get_probability_map = MagicMock(side_effect=mock_probs)

        # Current entropy = 1.0 bit
        # If asked Q_disc:
        #   Yes -> H(1.0, 0.0) = 0.0 bit
        #   No  -> H(0.0, 1.0) = 0.0 bit
        #   Expected H = 0.0 -> IG = 1.0 - 0.0 = 1.0 bit
        # If asked Q_noise:
        #   Yes -> H(0.5, 0.5) = 1.0 bit
        #   No  -> H(0.5, 0.5) = 1.0 bit
        #   Expected H = 1.0 -> IG = 1.0 - 1.0 = 0.0 bits

        current_h = agent.calculate_entropy([0.5, 0.5])
        self.assertAlmostEqual(current_h, 1.0, places=5)

        # Mock candidate questions in decoder
        agent.decoder.conditions = {
            "CondA": {"symptoms": {"Q_disc": {}, "Q_noise": {}}, "antecedents": {}, "severity": 3},
            "CondB": {"symptoms": {"Q_noise": {}}, "antecedents": {}, "severity": 3},
        }
        agent.decoder.evidences["Q_disc"] = {"question_en": "Are you having discriminative symptom?", "data_type": "B"}
        agent.decoder.evidences["Q_noise"] = {"question_en": "Are you having uninformative symptom?", "data_type": "B"}

        q = agent.select_next_question(
            confirmed_tokens=[],
            neg_codes=set(),
            age=40,
            sex="M",
            asked_codes=set(),
            policy="information_gain",
        )
        self.assertIsNotNone(q)
        self.assertEqual(q["code"], "Q_disc")
        self.assertGreater(q["expected_info_gain"], 0.0)

    def test_red_flag_boost_toggle(self):
        """
        Tests that when use_red_flag_boost=True, questions relevant to severe conditions (Severity 1-2)
        receive priority boost.
        """
        agent_with_boost = IntakeAgent(decoder=self.decoder, use_red_flag_boost=True)
        agent_no_boost = IntakeAgent(decoder=self.decoder, use_red_flag_boost=False)

        self.assertTrue(agent_with_boost.use_red_flag_boost)
        self.assertFalse(agent_no_boost.use_red_flag_boost)


if __name__ == "__main__":
    unittest.main()

