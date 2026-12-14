"""
Unit tests for Tri-State Feature Encoding (Step 5)
==================================================
Verifies:
1. Confirmed symptoms activate only the confirmed channel.
2. Denied symptoms activate only the denied channel.
3. Unknown symptoms have 0.0 in both channels.
4. Categorical denial prefix matching (e.g. denying E_54 activates all E_54_@_V_... in denied channel).
5. Demographics (age normalized to [0,1], sex mapped to 1.0/0.0).
"""

import unittest
import numpy as np

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine


class TestTriStateFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = DDXPlusDecoder(
            evidences_path="data/raw/release_evidences.json",
            conditions_path="data/raw/release_conditions.json",
        )
        cls.engine = DiagnosticEngine(decoder=cls.decoder)
        # Toy vocab with binary and categorical tokens
        cls.engine.vocab = [
            "E_14",              # Dyspnea
            "E_50",              # Sweating
            "E_54_@_V_161",      # Pain: epigastric
            "E_54_@_V_162",      # Pain: retrosternal
            "E_91",              # Fever
            "E_201",             # Cough
        ]
        cls.engine.token_to_idx = {tok: i for i, tok in enumerate(cls.engine.vocab)}
        cls.engine._build_code_to_vocab_indices()

    def test_feature_dimensions(self):
        # 2 demographic + 2 * len(vocab)
        expected_dim = 2 + 2 * len(self.engine.vocab)
        self.assertEqual(self.engine.feature_dim, expected_dim)

    def test_demographics_encoding(self):
        vec_m = self.engine.build_feature_vector(age=45, sex="M")
        self.assertAlmostEqual(vec_m[0], 0.45)
        self.assertEqual(vec_m[1], 1.0)

        vec_f = self.engine.build_feature_vector(age=80, sex="F")
        self.assertAlmostEqual(vec_f[0], 0.80)
        self.assertEqual(vec_f[1], 0.0)

    def test_confirmed_symptoms_channel(self):
        v_len = len(self.engine.vocab)
        vec = self.engine.build_feature_vector(
            age=30,
            sex="M",
            confirmed_symptoms=["E_91", "E_201"],
            denied_symptoms=[],
        )

        idx_fever = self.engine.token_to_idx["E_91"]
        idx_cough = self.engine.token_to_idx["E_201"]
        idx_dyspnea = self.engine.token_to_idx["E_14"]

        # Confirmed channel [2, 2 + v_len)
        self.assertEqual(vec[2 + idx_fever], 1.0)
        self.assertEqual(vec[2 + idx_cough], 1.0)
        self.assertEqual(vec[2 + idx_dyspnea], 0.0)  # Unknown

        # Denied channel [2 + v_len, 2 + 2 * v_len)
        self.assertEqual(vec[2 + v_len + idx_fever], 0.0)
        self.assertEqual(vec[2 + v_len + idx_cough], 0.0)
        self.assertEqual(vec[2 + v_len + idx_dyspnea], 0.0)

    def test_denied_symptoms_channel(self):
        v_len = len(self.engine.vocab)
        vec = self.engine.build_feature_vector(
            age=50,
            sex="F",
            confirmed_symptoms=["E_201"],
            denied_symptoms=["E_91"],
        )

        idx_fever = self.engine.token_to_idx["E_91"]
        idx_cough = self.engine.token_to_idx["E_201"]

        # Cough is confirmed: 1 in confirmed, 0 in denied
        self.assertEqual(vec[2 + idx_cough], 1.0)
        self.assertEqual(vec[2 + v_len + idx_cough], 0.0)

        # Fever is denied: 0 in confirmed, 1 in denied
        self.assertEqual(vec[2 + idx_fever], 0.0)
        self.assertEqual(vec[2 + v_len + idx_fever], 1.0)

    def test_unknown_symptoms_remain_zero_in_both_channels(self):
        v_len = len(self.engine.vocab)
        vec = self.engine.build_feature_vector(
            age=25,
            sex="M",
            confirmed_symptoms=["E_201"],
            denied_symptoms=["E_91"],
        )

        idx_dyspnea = self.engine.token_to_idx["E_14"]
        idx_sweat = self.engine.token_to_idx["E_50"]

        # Dyspnea and sweating were never asked/specified -> 0 in both channels
        self.assertEqual(vec[2 + idx_dyspnea], 0.0)
        self.assertEqual(vec[2 + v_len + idx_dyspnea], 0.0)
        self.assertEqual(vec[2 + idx_sweat], 0.0)
        self.assertEqual(vec[2 + v_len + idx_sweat], 0.0)

    def test_categorical_denial_prefix_expansion(self):
        v_len = len(self.engine.vocab)
        # Denying parent base code "E_54" (pain location)
        vec = self.engine.build_feature_vector(
            age=40,
            sex="M",
            confirmed_symptoms=[],
            denied_symptoms=["E_54"],
        )

        idx_161 = self.engine.token_to_idx["E_54_@_V_161"]
        idx_162 = self.engine.token_to_idx["E_54_@_V_162"]

        # All sub-options under E_54 must be activated in the denied channel
        self.assertEqual(vec[2 + v_len + idx_161], 1.0)
        self.assertEqual(vec[2 + v_len + idx_162], 1.0)
        # And neither should be in confirmed channel
        self.assertEqual(vec[2 + idx_161], 0.0)
        self.assertEqual(vec[2 + idx_162], 0.0)


if __name__ == "__main__":
    unittest.main()

