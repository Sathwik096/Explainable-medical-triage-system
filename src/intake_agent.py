"""
Multi-Turn Agentic Patient Intake System (Step 3)
=================================================
Autonomous clinical intake agent capable of:
1. Information Gain (Entropy Reduction) question selection:
   IG(Q) = H(D) - sum_a P(a|Q) H(D|a, Q)
2. Decoupled Red-Flag Priority toggle (use_red_flag_boost=True/False)
3. Multiple question selection policies for benchmarking:
   - "information_gain": Maximizes expected Shannon entropy reduction
   - "heuristic": Legacy frequency/ranking across top candidate conditions
   - "random": Unbiased uniform selection across valid questions
4. Clinical prerequisite hierarchy enforcement:
   Child questions (pain characteristics, rash appearance) are never asked
   until the parent symptom is confirmed positive.
5. Standardized Physician Handoff & Triage Report generation.
"""

from __future__ import annotations

import ast
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine


class PatientSimulator:
    """
    Simulates a patient answering medical inquiries based on their ground-truth DDXPlus profile.
    Maintains full audit history of questions asked and answers provided.
    Does not convert unqueried symptoms into denials (unknown remains unknown).
    """

    def __init__(
        self,
        patient_data: Union[pd.Series, Dict[str, Any]],
        decoder: Optional[DDXPlusDecoder] = None,
    ):
        self.decoder = decoder or DDXPlusDecoder()

        if isinstance(patient_data, pd.Series):
            self.data = patient_data.to_dict()
        else:
            self.data = dict(patient_data)

        self.age: int = int(self.data.get("AGE", 0))
        self.sex: str = str(self.data.get("SEX", "M")).upper()
        self.pathology: str = str(self.data.get("PATHOLOGY", "Unknown"))
        self.initial_evidence: str = str(self.data.get("INITIAL_EVIDENCE", ""))

        raw_evs = self.data.get("EVIDENCES", [])
        if isinstance(raw_evs, str):
            try:
                self.evidences_list: List[str] = ast.literal_eval(raw_evs)
            except Exception:
                self.evidences_list = [raw_evs]
        elif isinstance(raw_evs, list):
            self.evidences_list = [str(x) for x in raw_evs]
        else:
            self.evidences_list = []

        self.evidences_set: Set[str] = set(self.evidences_list)
        self.inquiry_history: List[Dict[str, Any]] = []

    def answer_question(self, question_code: str) -> Dict[str, Any]:
        """
        Answers an inquiry regarding a base evidence code (e.g. 'E_91' or 'E_54').
        Returns a structured dictionary indicating whether the evidence is present.
        """
        # 1. Exact match (Binary positive)
        if question_code in self.evidences_set:
            decoded = self.decoder.decode_token(question_code)
            res = {
                "question_code": question_code,
                "is_present": True,
                "confirmed_token": question_code,
                "value": decoded["value_meaning"],
                "answer_text": "Yes",
            }
            self.inquiry_history.append(res)
            return res

        # 2. Categorical / multi-choice prefix match (e.g. 'E_54_@_V_161')
        prefix = f"{question_code}_@_"
        matching_tokens = [tok for tok in self.evidences_set if tok.startswith(prefix)]

        if matching_tokens:
            matched_token = matching_tokens[0]
            decoded = self.decoder.decode_token(matched_token)
            res = {
                "question_code": question_code,
                "is_present": True,
                "confirmed_token": matched_token,
                "value": decoded["value_meaning"],
                "answer_text": f"Yes ({decoded['value_meaning']})",
            }
            self.inquiry_history.append(res)
            return res

        # 3. Absent symptom
        res = {
            "question_code": question_code,
            "is_present": False,
            "confirmed_token": None,
            "value": None,
            "answer_text": "No",
        }
        self.inquiry_history.append(res)
        return res


class IntakeAgent:
    """
    Autonomous clinical intake agent that conducts goal-oriented multi-turn patient interviews.
    """

    SCREENING_SYMPTOMS: List[str] = [
        "E_201",  # Cough
        "E_91",   # Fever / Chills
        "E_53",   # Pain somewhere (Parent of E_54-E_59)
        "E_181",  # Nasal congestion / runny nose
        "E_88",   # Severe fatigue
        "E_50",   # Significant sweating
        "E_121",  # Headache
        "E_129",  # Skin lesions / rash (Parent of E_130-E_136)
        "E_14",   # Breathing difficulty
        "E_77",   # Sputum / phlegm
    ]

    def __init__(
        self,
        engine: Optional[DiagnosticEngine] = None,
        decoder: Optional[DDXPlusDecoder] = None,
        use_red_flag_boost: bool = True,
        question_policy: str = "information_gain",
        use_prerequisite_gating: bool = True,
    ):
        self.decoder = decoder or DDXPlusDecoder()
        self.engine = engine or DiagnosticEngine(
            decoder=self.decoder, model_path="models/diagnostic_model.joblib"
        )
        self.use_red_flag_boost: bool = use_red_flag_boost
        self.question_policy: str = question_policy
        self.use_prerequisite_gating: bool = use_prerequisite_gating

    @staticmethod
    def calculate_entropy(probabilities: List[float]) -> float:
        """Calculates Shannon Entropy in bits: H(P) = -sum(p * log2(p))."""
        entropy = 0.0
        for p in probabilities:
            if p > 1e-9:
                entropy -= p * math.log2(p)
        return float(entropy)

    def get_adjusted_differential(
        self,
        pos_tokens: List[str],
        neg_codes: Set[str],
        age: int,
        sex: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Computes the differential diagnosis natively via DiagnosticEngine using
        both confirmed positive symptoms and denied symptoms (tri-state evidence).
        Replaces the old heuristic multiplier hack.
        """
        return self.engine.get_differential(
            confirmed_symptoms=pos_tokens,
            denied_symptoms=neg_codes,
            age=age,
            sex=sex,
            top_k=top_k,
        )

    def compute_differential_with_negatives(
        self,
        confirmed_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        denied_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        age: Union[int, float] = 0,
        sex: str = "M",
        top_k: int = 5,
        *args,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Passes confirmed and denied symptoms directly into diagnostic engine."""
        pos = confirmed_symptoms if confirmed_symptoms is not None else []
        neg = denied_symptoms if denied_symptoms is not None else set()
        return self.get_adjusted_differential(
            pos_tokens=pos, neg_codes=neg, age=int(age), sex=str(sex), top_k=top_k
        )

    def _get_probability_map(
        self,
        pos_tokens: List[str],
        neg_codes: Set[str],
        age: int,
        sex: str,
    ) -> Dict[str, float]:
        """Internal helper returning normalized probability dictionary over all 49 classes."""
        return self.engine.predict_proba(
            confirmed_symptoms=pos_tokens,
            denied_symptoms=neg_codes,
            age=age,
            sex=sex,
        )

    def select_next_question(
        self,
        confirmed_tokens: List[str],
        neg_codes: Set[str],
        age: int,
        sex: str,
        asked_codes: Set[str],
        policy: Optional[str] = None,
        include_negatives: bool = True,
        use_prerequisite_gating: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Selects the next question according to the specified policy:
        - 'information_gain': Maximizes Shannon Information Gain IG(Q) = H(D) - E[H(D|Q)]
          with optional red-flag boost (use_red_flag_boost).
        - 'heuristic': Scores questions based on frequency across top candidate conditions.
        - 'random': Selects uniformly at random from valid unasked candidates.

        Enforces prerequisite parent questions before dependent child questions when gating is True.
        """
        active_policy = policy or self.question_policy
        enforce_gating = self.use_prerequisite_gating if use_prerequisite_gating is None else use_prerequisite_gating
        effective_neg = neg_codes if include_negatives else set()
        curr_probs = self._get_probability_map(confirmed_tokens, effective_neg, age, sex)
        sorted_diff = sorted(curr_probs.items(), key=lambda x: x[1], reverse=True)

        raw_candidates: Set[str] = set()

        # A. Child evidences of confirmed positive parent symptoms
        for tok in confirmed_tokens:
            base = tok.split("_@_")[0]
            if base in self.decoder.evidences:
                children = [
                    e_code
                    for e_code, e_meta in self.decoder.evidences.items()
                    if e_meta.get("code_question") == base and e_code != base
                ]
                for ch in children:
                    if ch not in asked_codes:
                        raw_candidates.add(ch)

        # B. Symptoms & antecedents from the top candidate conditions (top 10)
        for c, p in sorted_diff[:10]:
            cond_meta = self.decoder.conditions.get(c, {})
            for s in cond_meta.get("symptoms", {}):
                if s not in asked_codes:
                    raw_candidates.add(s)
            for a in cond_meta.get("antecedents", {}):
                if a not in asked_codes:
                    raw_candidates.add(a)

        # C. Common screening symptoms
        for sc in self.SCREENING_SYMPTOMS:
            if sc not in asked_codes:
                raw_candidates.add(sc)

        if not raw_candidates:
            return None

        # Filter candidates based on clinical prerequisite dependency if gating enabled
        if enforce_gating:
            valid_candidates: Set[str] = set()
            for cand in raw_candidates:
                cand_meta = self.decoder.evidences.get(cand, {})
                parent_code = cand_meta.get("code_question")
                if parent_code and parent_code != cand:
                    # Parent question must be confirmed positive before asking child
                    parent_is_positive = any(
                        tok == parent_code or tok.startswith(f"{parent_code}_@_")
                        for tok in confirmed_tokens
                    )
                    if not parent_is_positive:
                        # Parent is not yet confirmed. Ask parent first if not already asked
                        if parent_code not in asked_codes:
                            valid_candidates.add(parent_code)
                        continue
                valid_candidates.add(cand)
        else:
            valid_candidates = raw_candidates

        if not valid_candidates:
            return None

        best_candidate: Optional[str] = None
        best_score: float = -999.0
        best_ig: float = 0.0

        # --- Policy 1: Random ---
        if active_policy == "random":
            best_candidate = random.choice(sorted(list(valid_candidates)))
            best_ig = 0.0

        # --- Policy 2: Old Heuristic (Frequency across top candidate diseases) ---
        elif active_policy == "heuristic":
            for q in sorted(list(valid_candidates)):
                h_score = sum(
                    p for c, p in sorted_diff[:10]
                    if q in self.decoder.conditions.get(c, {}).get("symptoms", {})
                    or q in self.decoder.conditions.get(c, {}).get("antecedents", {})
                )
                if h_score > best_score:
                    best_score = h_score
                    best_candidate = q
            best_ig = max(0.0, best_score)

        # --- Policy 3: Information Gain (Default & Recommended, Vectorized) ---
        else:
            sorted_candidates = sorted(list(valid_candidates))
            K = len(sorted_candidates)

            # Shannon Entropy H(D) of current distribution in bits
            current_probs_arr = np.array(list(curr_probs.values()), dtype=np.float32)
            pos_mask = current_probs_arr > 1e-9
            current_h = float(-np.sum(current_probs_arr[pos_mask] * np.log2(current_probs_arr[pos_mask])))

            # Check if any top candidate has high clinical severity (1 or 2)
            severe_conditions_in_diff = [
                c for c, p in sorted_diff[:5]
                if self.decoder.decode_condition(c)["severity"] in [1, 2] and p > 0.03
            ]

            # Fast vectorized calculation if classifier is available, unmocked, and tokens are in vocab
            is_mocked = hasattr(self._get_probability_map, "mock_calls") or hasattr(self._get_probability_map, "side_effect")
            can_vectorize = (
                not is_mocked
                and self.engine.is_trained
                and self.engine.classifier is not None
                and all((q in self.engine.token_to_idx or (self.engine.code_to_vocab_indices and q in self.engine.code_to_vocab_indices)) for q in sorted_candidates)
            )

            if can_vectorize:
                base_vec = self.engine.build_feature_vector(
                    age=age, sex=sex, confirmed_symptoms=confirmed_tokens, denied_symptoms=neg_codes
                )
                batch_vecs = np.tile(base_vec, (2 * K, 1))
                v_len = len(self.engine.vocab)

                p_q1_list = []
                for i, q in enumerate(sorted_candidates):
                    # Row 2*i: Hypothesis Q answered Yes
                    idx = self.engine.token_to_idx.get(q)
                    if idx is not None:
                        batch_vecs[2 * i, 2 + idx] = 1.0

                    # Row 2*i + 1: Hypothesis Q answered No (Denied)
                    if self.engine.code_to_vocab_indices:
                        for d_idx in self.engine.code_to_vocab_indices.get(q, []):
                            batch_vecs[2 * i + 1, 2 + v_len + d_idx] = 1.0
                    else:
                        if idx is not None:
                            batch_vecs[2 * i + 1, 2 + v_len + idx] = 1.0

                    p_q1 = sum(
                        p for c, p in sorted_diff[:15]
                        if q in self.decoder.conditions.get(c, {}).get("symptoms", {})
                        or q in self.decoder.conditions.get(c, {}).get("antecedents", {})
                    )
                    p_q1 = max(0.05, min(0.95, p_q1))
                    p_q1_list.append(p_q1)

                all_probs = self.engine.fast_predict_proba_batch(batch_vecs)
                safe_probs = np.maximum(all_probs, 1e-12)
                all_h = -np.sum(all_probs * np.log2(safe_probs), axis=1)

                for i, q in enumerate(sorted_candidates):
                    p_q1 = p_q1_list[i]
                    p_q0 = 1.0 - p_q1
                    h_yes = all_h[2 * i]
                    h_no = all_h[2 * i + 1]

                    expected_h = (p_q1 * h_yes) + (p_q0 * h_no)
                    ig = current_h - expected_h
                    score = ig

                    if self.use_red_flag_boost and severe_conditions_in_diff:
                        is_red_flag = any(
                            q in self.decoder.conditions.get(sc, {}).get("symptoms", {})
                            or q in self.decoder.conditions.get(sc, {}).get("antecedents", {})
                            for sc in severe_conditions_in_diff
                        )
                        if is_red_flag:
                            score = ig * 1.5 + 0.15

                    if score > best_score:
                        best_score = score
                        best_ig = ig
                        best_candidate = q
            else:
                for q in sorted_candidates:
                    p_q1 = sum(
                        p for c, p in sorted_diff[:15]
                        if q in self.decoder.conditions.get(c, {}).get("symptoms", {})
                        or q in self.decoder.conditions.get(c, {}).get("antecedents", {})
                    )
                    p_q1 = max(0.05, min(0.95, p_q1))
                    p_q0 = 1.0 - p_q1

                    probs_yes = self._get_probability_map(confirmed_tokens + [q], neg_codes, age, sex)
                    h_yes = self.calculate_entropy(list(probs_yes.values()))

                    probs_no = self._get_probability_map(confirmed_tokens, neg_codes | {q}, age, sex)
                    h_no = self.calculate_entropy(list(probs_no.values()))

                    expected_h = (p_q1 * h_yes) + (p_q0 * h_no)
                    ig = current_h - expected_h
                    score = ig

                    if self.use_red_flag_boost and severe_conditions_in_diff:
                        is_red_flag = any(
                            q in self.decoder.conditions.get(sc, {}).get("symptoms", {})
                            or q in self.decoder.conditions.get(sc, {}).get("antecedents", {})
                            for sc in severe_conditions_in_diff
                        )
                        if is_red_flag:
                            score = ig * 1.5 + 0.15

                    if score > best_score:
                        best_score = score
                        best_ig = ig
                        best_candidate = q

        if best_candidate is None:
            best_candidate = sorted(list(valid_candidates))[0]

        cand_meta = self.decoder.evidences.get(best_candidate, {})
        data_type = cand_meta.get("data_type", "B")
        raw_meanings = cand_meta.get("value_meaning", {})

        options_map: Dict[str, str] = {}
        for val_id, mean_dict in raw_meanings.items():
            if isinstance(mean_dict, dict):
                label = mean_dict.get("en", mean_dict.get("fr", val_id))
            else:
                label = str(mean_dict)
            if label.strip() and label.lower() != "na":
                options_map[val_id] = label

        possible_vals = cand_meta.get("possible-values", [])
        is_numeric_scale = (
            len(possible_vals) > 0
            and all(isinstance(v, (int, float)) for v in possible_vals)
        )

        return {
            "code": best_candidate,
            "question_en": cand_meta.get("question_en", f"Do you experience {best_candidate}?"),
            "is_antecedent": cand_meta.get("is_antecedent", False),
            "data_type": data_type,
            "is_numeric_scale": is_numeric_scale,
            "numeric_range": (min(possible_vals), max(possible_vals)) if is_numeric_scale else None,
            "options_map": options_map,
            "expected_info_gain": round(max(0.0, best_ig), 4),
            "policy_used": active_policy,
        }

    def run_intake(
        self,
        patient_sim: PatientSimulator,
        confidence_threshold: float = 0.80,
        max_turns: int = 10,
        policy: Optional[str] = None,
        include_negatives: bool = True,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a complete multi-turn intake session with a patient simulator.
        Returns the structured consultation log, final differential diagnosis, and triage report.
        If include_negatives=False, denied symptoms are not passed to the diagnostic engine
        (used for Ablation B: evaluate impact of pertinent negative evidence).
        """
        age = patient_sim.age
        sex = patient_sim.sex

        init_ev = patient_sim.initial_evidence
        confirmed_tokens: List[str] = [init_ev] if init_ev else []
        asked_codes: Set[str] = {init_ev.split("_@_")[0]} if init_ev else set()
        neg_codes: Set[str] = set()

        confirmed_positives: List[Dict[str, Any]] = []
        confirmed_negatives: List[Dict[str, Any]] = []

        if init_ev:
            init_decoded = self.decoder.decode_token(init_ev)
            confirmed_positives.append(init_decoded)

        conversation_turns: List[Dict[str, Any]] = []
        stopped_reason = "max_turns_reached"

        for turn in range(1, max_turns + 1):
            effective_neg = neg_codes if include_negatives else set()
            next_q = self.select_next_question(
                confirmed_tokens=confirmed_tokens,
                neg_codes=effective_neg,
                age=age,
                sex=sex,
                asked_codes=asked_codes,
                policy=policy,
            )

            if next_q is None:
                stopped_reason = "no_further_questions"
                break

            q_code = next_q["code"]
            asked_codes.add(q_code)

            answer_dict = patient_sim.answer_question(q_code)

            if answer_dict["is_present"]:
                confirmed_tok = answer_dict["confirmed_token"]
                confirmed_tokens.append(confirmed_tok)
                decoded_sym = self.decoder.decode_token(confirmed_tok)
                confirmed_positives.append(decoded_sym)
            else:
                neg_codes.add(q_code)
                neg_decoded = self.decoder.decode_token(q_code)
                confirmed_negatives.append(neg_decoded)

            effective_neg = neg_codes if include_negatives else set()
            current_diff = self.get_adjusted_differential(
                pos_tokens=confirmed_tokens, neg_codes=effective_neg, age=age, sex=sex, top_k=3
            )

            turn_record = {
                "turn": turn,
                "question_code": q_code,
                "question_text": next_q["question_en"],
                "answer_text": answer_dict["answer_text"],
                "is_present": answer_dict["is_present"],
                "expected_info_gain": next_q["expected_info_gain"],
                "differential_after_turn": current_diff,
            }
            conversation_turns.append(turn_record)

            if verbose:
                print(f"\n[Turn {turn}] Top: {current_diff[0]['condition']} ({current_diff[0]['probability_percent']}%)")
                print(f"  Agent: {next_q['question_en']}")
                print(f"  Patient: {answer_dict['answer_text']}")

            if current_diff[0]["probability"] >= confidence_threshold:
                stopped_reason = "confidence_threshold_reached"
                if verbose:
                    print(f"Reached confidence threshold: {current_diff[0]['probability_percent']}% >= {confidence_threshold*100}%")
                break

        final_diff = self.get_adjusted_differential(
            pos_tokens=confirmed_tokens,
            neg_codes=neg_codes if include_negatives else set(),
            age=age,
            sex=sex,
            top_k=5,
        )
        top_prediction = final_diff[0]
        ground_truth = patient_sim.pathology

        is_top1_correct = (top_prediction["condition"] == ground_truth)
        is_top3_correct = ground_truth in [c["condition"] for c in final_diff[:3]]
        is_top5_correct = ground_truth in [c["condition"] for c in final_diff[:5]]

        summary = {
            "patient_age": age,
            "patient_sex": sex,
            "ground_truth_pathology": ground_truth,
            "predicted_pathology": top_prediction["condition"],
            "prediction_confidence": top_prediction["probability_percent"],
            "is_top1_correct": is_top1_correct,
            "is_top3_correct": is_top3_correct,
            "is_top5_correct": is_top5_correct,
            "total_turns": len(conversation_turns),
            "stopped_reason": stopped_reason,
            "confirmed_positives_count": len(confirmed_positives),
            "confirmed_negatives_count": len(confirmed_negatives),
            "conversation_turns": conversation_turns,
            "confirmed_positives": confirmed_positives,
            "confirmed_negatives": confirmed_negatives,
            "final_differential": final_diff,
        }
        return summary

    def generate_triage_report(self, summary: Dict[str, Any]) -> str:
        """
        Formats an intake session summary into a standardized clinical triage & handoff report.
        """
        top_cond = summary["final_differential"][0]
        severity = top_cond["severity"]
        urgency_map = {
            1: "Emergency (Immediate Life Support / Resuscitation)",
            2: "Urgent (Emergency Department Evaluation)",
            3: "Moderate (Same-day Urgent Care / Clinic Visit)",
            4: "Routine (Scheduled Primary Care Consultation)",
            5: "Self-Care (Home Management & Monitoring)",
        }
        urgency_text = urgency_map.get(severity, f"Level {severity}")

        diff_lines = []
        for i, c in enumerate(summary["final_differential"][:4], 1):
            diff_lines.append(
                f"  {i}. {c['condition']:<28} | Prob: {c['probability_percent']:>5.1f}% | ICD-10: {c['icd10']:<8} | Severity: {c['severity']}/5"
            )
        diff_str = "\n".join(diff_lines)

        pos_lines = [f"  + {p['clinical_text']}" for p in summary["confirmed_positives"]]
        pos_str = "\n".join(pos_lines) if pos_lines else "  None reported"

        neg_lines = [f"  - {n['question_en']} -> Denied (Absent)" for n in summary["confirmed_negatives"]]
        neg_str = "\n".join(neg_lines) if neg_lines else "  None queried"

        report = f"""================ CLINICAL INTAKE & TRIAGE REPORT ================
DEMOGRAPHICS:
  Age: {summary['patient_age']} | Sex: {'Male' if summary['patient_sex'] == 'M' else 'Female'}

PRIMARY DIAGNOSTIC IMPRESSION:
  Suspected Condition: {top_cond['condition']}
  Confidence:          {top_cond['probability_percent']}%
  ICD-10 Code:         {top_cond['icd10']}
  Severity Tier:       {severity}/5

TRIAGE ASSESSMENT:
  Triage Urgency:      {urgency_text}
  Total Turns Taken:   {summary['total_turns']} questions asked
  Intake Status:       {summary['stopped_reason']}

CONFIRMED POSITIVE SYMPTOMS & ANTECEDENTS ({summary['confirmed_positives_count']}):
{pos_str}

RELEVANT NEGATIVES (DENIED BY PATIENT) ({summary['confirmed_negatives_count']}):
{neg_str}

RANKED DIFFERENTIAL DIAGNOSIS:
{diff_str}
================================================================="""
        return report

