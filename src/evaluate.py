"""
Evaluation Module for Agentic Intake Policies (Step 4)
======================================================
Benchmarks multi-turn clinical intake policies:
1. "random": Random valid inquiry selection
2. "heuristic": Frequency-based candidate ranking
3. "information_gain": Shannon Information Gain maximization

Computes:
- Accuracy vs. Questions Asked trajectory
- Average question efficiency to diagnostic convergence
- Convergence rate (% reaching confidence threshold within budget)
- Clinical safety: Miss rates for critical conditions (Severity 1 and 2)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, precision_score, recall_score
from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import IntakeAgent, PatientSimulator


def evaluate_policy_on_cohort(
    agent: IntakeAgent,
    cohort_df: pd.DataFrame,
    policy: str,
    max_turns: int = 10,
    confidence_threshold: float = 0.80,
    include_negatives: bool = True,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluates an intake agent under a specific question selection policy
    across a cohort of test patient records.
    """
    records: List[Dict[str, Any]] = []
    # Turn-by-turn accuracy tracking: turn -> list of bools
    turn_accuracies: Dict[int, List[bool]] = {t: [] for t in range(1, max_turns + 1)}

    t0 = time.time()
    n_patients = len(cohort_df)

    for i, (_, row) in enumerate(cohort_df.iterrows()):
        sim = PatientSimulator(patient_data=row, decoder=agent.decoder)
        summary = agent.run_intake(
            patient_sim=sim,
            confidence_threshold=confidence_threshold,
            max_turns=max_turns,
            policy=policy,
            include_negatives=include_negatives,
            verbose=False,
        )

        gt = summary["ground_truth_pathology"]
        pred = summary["predicted_pathology"]
        top1_correct = bool(summary["is_top1_correct"])
        top3_correct = bool(summary["is_top3_correct"])
        converged = (summary["stopped_reason"] == "confidence_threshold_reached")
        turns_taken = summary["total_turns"]

        # Clinical severity of ground truth condition
        cond_meta = agent.decoder.decode_condition(gt)
        severity = cond_meta.get("severity", 3)
        is_severe = severity in [1, 2]
        missed_severe = is_severe and not top1_correct

        records.append({
            "patient_index": i,
            "policy": policy,
            "ground_truth": gt,
            "severity": severity,
            "is_severe": is_severe,
            "predicted": pred,
            "confidence": summary["prediction_confidence"],
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "converged": converged,
            "stopped_reason": summary["stopped_reason"],
            "questions_asked": turns_taken,
            "missed_severe": missed_severe,
        })

        # Track trajectory across turns 1..max_turns
        # For turns taken, check top-1 at that turn; for turns after stopping, carry forward final answer
        history = summary["conversation_turns"]
        for t in range(1, max_turns + 1):
            if t <= len(history):
                diff_at_t = history[t - 1]["differential_after_turn"]
                t_pred = diff_at_t[0]["condition"] if diff_at_t else pred
                turn_accuracies[t].append(t_pred == gt)
            else:
                # Carried forward once stopped
                turn_accuracies[t].append(top1_correct)

        if verbose and (i + 1) % 100 == 0:
            print(f"[{policy}] Processed {i + 1}/{n_patients} patients...", flush=True)

    results_df = pd.DataFrame(records)
    elapsed = time.time() - t0

    # Summary statistics
    total_severe = results_df["is_severe"].sum()
    severe_misses = results_df["missed_severe"].sum()
    severe_miss_rate = (severe_misses / total_severe) if total_severe > 0 else 0.0

    trajectory = {t: float(np.mean(turn_accuracies[t])) for t in range(1, max_turns + 1)}

    # F1 scores
    f1_macro = float(f1_score(results_df["ground_truth"], results_df["predicted"], average="macro", zero_division=0))
    f1_weighted = float(f1_score(results_df["ground_truth"], results_df["predicted"], average="weighted", zero_division=0))

    metrics = {
        "policy": policy,
        "n_patients": n_patients,
        "top1_accuracy": float(results_df["top1_correct"].mean()),
        "top3_accuracy": float(results_df["top3_correct"].mean()),
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "average_questions": float(results_df["questions_asked"].mean()),
        "median_questions": float(results_df["questions_asked"].median()),
        "convergence_rate": float(results_df["converged"].mean()),
        "total_severe_cases": int(total_severe),
        "severe_misses": int(severe_misses),
        "severe_miss_rate": float(severe_miss_rate),
        "trajectory": trajectory,
        "elapsed_seconds": round(elapsed, 2),
    }

    return results_df, metrics

