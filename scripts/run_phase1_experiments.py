"""
Phase 1 Experimental Suite: Large-Scale Validation (N=2,500)
=============================================================
Conducts experimentally validated, reproducible benchmarking for the IEEE paper:
1. Baseline comparisons (Chief Complaint Only, Random, Heuristic, Info Gain, Info Gain + Red Flag)
2. Evidence ablations (Full, Without Negatives, Without Red-Flag Boost)
3. Question budget analysis (Max budgets: 4, 6, 8, 12, 16)
4. Statistical significance (95% CI, paired McNemar tests)
5. Per-pathology precision/recall/F1 and confusion matrix analysis
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import IntakeAgent, PatientSimulator
from src.evaluate import evaluate_policy_on_cohort


def compute_confidence_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes Wilson score interval for binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = (z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)) / denom
    return round(float(center - margin) * 100, 2), round(float(center + margin) * 100, 2)


def compute_mcnemar(y_true: List[str], preds_a: List[str], preds_b: List[str]) -> Tuple[float, float]:
    """
    Computes McNemar's chi-square test statistic and p-value for paired binary predictions:
    b: A correct, B incorrect
    c: A incorrect, B correct
    chi2 = (|b - c| - 1)^2 / (b + c)
    """
    correct_a = [yt == pa for yt, pa in zip(y_true, preds_a)]
    correct_b = [yt == pb for yt, pb in zip(y_true, preds_b)]

    b = sum(1 for ca, cb in zip(correct_a, correct_b) if ca and not cb)
    c = sum(1 for ca, cb in zip(correct_a, correct_b) if not ca and cb)

    total_discordant = b + c
    if total_discordant == 0:
        return 0.0, 1.0

    # With continuity correction
    chi2 = (abs(b - c) - 1.0) ** 2 / total_discordant
    p_value = 1.0 - stats.chi2.cdf(chi2, df=1)
    return round(float(chi2), 3), float(p_value)


def evaluate_chief_complaint_baseline(
    engine: DiagnosticEngine,
    decoder: DDXPlusDecoder,
    cohort_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluates turn-0 chief complaint only (no interaction)."""
    t0 = time.time()
    records = []
    y_true = []
    y_pred = []

    for i, (_, row) in enumerate(cohort_df.iterrows()):
        sim = PatientSimulator(patient_data=row, decoder=decoder)
        init_ev = sim.initial_evidence
        pos_tokens = [init_ev] if init_ev else []
        diff = engine.get_differential(
            confirmed_symptoms=pos_tokens,
            denied_symptoms=set(),
            age=sim.age,
            sex=sim.sex,
            top_k=5,
        )
        gt = sim.pathology
        top1 = diff[0]["condition"]
        top3_conditions = [d["condition"] for d in diff[:3]]
        
        cond_meta = decoder.decode_condition(gt)
        severity = cond_meta.get("severity", 3)
        is_severe = severity in [1, 2]

        top1_correct = (top1 == gt)
        top3_correct = (gt in top3_conditions)
        missed_severe = is_severe and not top1_correct

        records.append({
            "patient_index": i,
            "policy": "chief_complaint_only",
            "ground_truth": gt,
            "severity": severity,
            "is_severe": is_severe,
            "predicted": top1,
            "confidence": diff[0]["probability_percent"],
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "converged": False,
            "stopped_reason": "turn_0_chief_complaint",
            "questions_asked": 0,
            "missed_severe": missed_severe,
        })
        y_true.append(gt)
        y_pred.append(top1)

    elapsed = time.time() - t0
    res_df = pd.DataFrame(records)
    total_severe = res_df["is_severe"].sum()
    severe_misses = res_df["missed_severe"].sum()

    metrics = {
        "policy": "Chief Complaint Only",
        "n_patients": len(cohort_df),
        "top1_accuracy": float(res_df["top1_correct"].mean()),
        "top3_accuracy": float(res_df["top3_correct"].mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "average_questions": 0.0,
        "median_questions": 0.0,
        "convergence_rate": 0.0,
        "total_severe_cases": int(total_severe),
        "severe_misses": int(severe_misses),
        "severe_miss_rate": float(severe_misses / total_severe) if total_severe > 0 else 0.0,
        "elapsed_seconds": round(elapsed, 2),
    }
    return res_df, metrics


def main():
    print("=" * 70)
    print("  PHASE 1 EXPERIMENT RUNNER: N=2,500 COHORT BENCHMARK & ABLATIONS")
    print("=" * 70)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load components
    print("\n[1/6] Initializing Decoder and Trained Diagnostic Engine...")
    decoder = DDXPlusDecoder(
        evidences_path="data/raw/release_evidences.json",
        conditions_path="data/raw/release_conditions.json",
    )
    engine = DiagnosticEngine(
        decoder=decoder,
        model_path="models/diagnostic_model.joblib",
    )

    # 2. Sample 2,500 test patients reproducibly
    test_csv_path = Path("data/raw/release_test_patients.csv")
    print(f"[2/6] Sampling N=2,500 test patients reproducibly (seed=42) from {test_csv_path}...")
    full_test_df = pd.read_csv(test_csv_path)
    cohort_df = full_test_df.sample(n=2500, random_state=42).reset_index(drop=True)
    cohort_indices = cohort_df.index.tolist()
    with open(results_dir / "eval_cohort_indices_2500.json", "w") as f:
        json.dump({"n_patients": len(cohort_df), "indices": cohort_indices}, f)

    pathology_dist = cohort_df["PATHOLOGY"].value_counts().to_dict()
    print(f"Cohort covers {len(pathology_dist)}/49 pathologies. Total patients: {len(cohort_df):,}")

    all_raw_dfs = {}

    # -------------------------------------------------------------
    # EXPERIMENT 1: BASELINE COMPARISONS (Turn-0 vs Random vs Heuristic vs IG vs IG+Boost)
    # -------------------------------------------------------------
    print("\n[3/6] Running Baseline Comparisons on N=2,500 patients (Budget=10, Threshold=0.80)...")
    baseline_records = []

    # 1a. Chief Complaint Only
    print("  -> Evaluating Baseline 1: Chief Complaint Only (Turn 0)...", flush=True)
    cc_df, cc_metrics = evaluate_chief_complaint_baseline(engine, decoder, cohort_df)
    all_raw_dfs["chief_complaint_only"] = cc_df
    ci_low, ci_high = compute_confidence_interval(int(cc_df["top1_correct"].sum()), len(cohort_df))
    baseline_records.append({
        "Method": "Chief Complaint Only (Turn 0)",
        "Top-1 (%)": round(cc_metrics["top1_accuracy"] * 100, 2),
        "95% CI": f"[{ci_low}, {ci_high}]",
        "Top-3 (%)": round(cc_metrics["top3_accuracy"] * 100, 2),
        "Macro-F1": round(cc_metrics["f1_macro"], 4),
        "Weighted-F1": round(cc_metrics["f1_weighted"], 4),
        "Avg Questions": 0.0,
        "Convergence (%)": 0.0,
        "Severe Miss (%)": round(cc_metrics["severe_miss_rate"] * 100, 2),
        "Latency (s)": cc_metrics["elapsed_seconds"],
    })

    # Interactive policies
    policy_configs = [
        ("Random Selection", "random", False, True, 10),
        ("Differential Heuristic", "heuristic", False, True, 10),
        ("Information Gain (Unweighted)", "information_gain", False, True, 10),
        ("Proposed: Info Gain + Red Flag", "information_gain", True, True, 10),
    ]

    for name, pol_code, red_flag, incl_neg, budget in policy_configs:
        print(f"  -> Evaluating: {name}...", flush=True)
        agent = IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=red_flag, question_policy=pol_code)
        sim_df, metrics = evaluate_policy_on_cohort(
            agent=agent,
            cohort_df=cohort_df,
            policy=pol_code,
            max_turns=budget,
            confidence_threshold=0.80,
            include_negatives=incl_neg,
            verbose=False,
        )
        key = name.lower().replace(" ", "_").replace(":", "").replace("+", "plus")
        all_raw_dfs[key] = sim_df

        ci_low, ci_high = compute_confidence_interval(int(sim_df["top1_correct"].sum()), len(cohort_df))
        baseline_records.append({
            "Method": name,
            "Top-1 (%)": round(metrics["top1_accuracy"] * 100, 2),
            "95% CI": f"[{ci_low}, {ci_high}]",
            "Top-3 (%)": round(metrics["top3_accuracy"] * 100, 2),
            "Macro-F1": round(metrics["f1_macro"], 4),
            "Weighted-F1": round(metrics["f1_weighted"], 4),
            "Avg Questions": round(metrics["average_questions"], 2),
            "Convergence (%)": round(metrics["convergence_rate"] * 100, 2),
            "Severe Miss (%)": round(metrics["severe_miss_rate"] * 100, 2),
            "Latency (s)": metrics["elapsed_seconds"],
        })

    baselines_df = pd.DataFrame(baseline_records)
    baselines_df.to_csv(results_dir / "phase1_baselines_2500.csv", index=False)
    print("\n--- BASELINE EVALUATION RESULTS ---")
    print(baselines_df.to_string(index=False))

    # -------------------------------------------------------------
    # EXPERIMENT 2: EVIDENCE ABLATION EXPERIMENTS (A, B, C)
    # -------------------------------------------------------------
    print("\n[4/6] Running Evidence Ablation Experiments (N=2,500, Budget=10)...")
    ablation_records = []

    # Exp A: Full Evidence (already run as Proposed: Info Gain + Red Flag)
    full_df = all_raw_dfs["proposed_info_gain_plus_red_flag"]
    f1_m_full = float(f1_score(full_df["ground_truth"], full_df["predicted"], average="macro", zero_division=0))
    f1_w_full = float(f1_score(full_df["ground_truth"], full_df["predicted"], average="weighted", zero_division=0))
    sev_m_full = (full_df["missed_severe"].sum() / full_df["is_severe"].sum()) * 100
    ci_l_a, ci_h_a = compute_confidence_interval(int(full_df["top1_correct"].sum()), len(cohort_df))

    ablation_records.append({
        "Experiment": "Exp A: Full System (Positives + Negatives + Red Flag)",
        "Top-1 (%)": round(full_df["top1_correct"].mean() * 100, 2),
        "95% CI": f"[{ci_l_a}, {ci_h_a}]",
        "Top-3 (%)": round(full_df["top3_correct"].mean() * 100, 2),
        "Macro-F1": round(f1_m_full, 4),
        "Weighted-F1": round(f1_w_full, 4),
        "Avg Questions": round(full_df["questions_asked"].mean(), 2),
        "Convergence (%)": round(full_df["converged"].mean() * 100, 2),
        "Severe Miss (%)": round(sev_m_full, 2),
    })

    # Exp B: Without Pertinent Negatives (include_negatives=False)
    print("  -> Evaluating Exp B: Without Pertinent Negatives...", flush=True)
    agent_no_neg = IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=True, question_policy="information_gain")
    df_no_neg, m_no_neg = evaluate_policy_on_cohort(
        agent=agent_no_neg,
        cohort_df=cohort_df,
        policy="information_gain",
        max_turns=10,
        confidence_threshold=0.80,
        include_negatives=False,
        verbose=False,
    )
    all_raw_dfs["ablation_no_negatives"] = df_no_neg
    ci_l_b, ci_h_b = compute_confidence_interval(int(df_no_neg["top1_correct"].sum()), len(cohort_df))
    ablation_records.append({
        "Experiment": "Exp B: Without Pertinent Negatives",
        "Top-1 (%)": round(m_no_neg["top1_accuracy"] * 100, 2),
        "95% CI": f"[{ci_l_b}, {ci_h_b}]",
        "Top-3 (%)": round(m_no_neg["top3_accuracy"] * 100, 2),
        "Macro-F1": round(m_no_neg["f1_macro"], 4),
        "Weighted-F1": round(m_no_neg["f1_weighted"], 4),
        "Avg Questions": round(m_no_neg["average_questions"], 2),
        "Convergence (%)": round(m_no_neg["convergence_rate"] * 100, 2),
        "Severe Miss (%)": round(m_no_neg["severe_miss_rate"] * 100, 2),
    })

    # Exp C: Without Red-Flag Boost (use_red_flag_boost=False)
    unweighted_df = all_raw_dfs["information_gain_(unweighted)"]
    f1_m_c = float(f1_score(unweighted_df["ground_truth"], unweighted_df["predicted"], average="macro", zero_division=0))
    f1_w_c = float(f1_score(unweighted_df["ground_truth"], unweighted_df["predicted"], average="weighted", zero_division=0))
    sev_m_c = (unweighted_df["missed_severe"].sum() / unweighted_df["is_severe"].sum()) * 100
    ci_l_c, ci_h_c = compute_confidence_interval(int(unweighted_df["top1_correct"].sum()), len(cohort_df))
    ablation_records.append({
        "Experiment": "Exp C: Without Red-Flag Prioritization",
        "Top-1 (%)": round(unweighted_df["top1_correct"].mean() * 100, 2),
        "95% CI": f"[{ci_l_c}, {ci_h_c}]",
        "Top-3 (%)": round(unweighted_df["top3_correct"].mean() * 100, 2),
        "Macro-F1": round(f1_m_c, 4),
        "Weighted-F1": round(f1_w_c, 4),
        "Avg Questions": round(unweighted_df["questions_asked"].mean(), 2),
        "Convergence (%)": round(unweighted_df["converged"].mean() * 100, 2),
        "Severe Miss (%)": round(sev_m_c, 2),
    })

    ablations_df = pd.DataFrame(ablation_records)
    ablations_df.to_csv(results_dir / "phase1_ablations_2500.csv", index=False)
    print("\n--- EVIDENCE ABLATION RESULTS ---")
    print(ablations_df.to_string(index=False))

    # -------------------------------------------------------------
    # EXPERIMENT 3: QUESTION BUDGET SWEEP (B in {4, 6, 8, 12, 16})
    # -------------------------------------------------------------
    print("\n[5/6] Running Question Budget Sweep (B in {4, 6, 8, 12, 16})...")
    budget_records = []
    budgets = [4, 6, 8, 12, 16]

    agent_budget = IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=True, question_policy="information_gain")

    for b in budgets:
        print(f"  -> Testing Maximum Budget B={b} questions...", flush=True)
        b_df, b_metrics = evaluate_policy_on_cohort(
            agent=agent_budget,
            cohort_df=cohort_df,
            policy="information_gain",
            max_turns=b,
            confidence_threshold=0.80,
            include_negatives=True,
            verbose=False,
        )
        ci_l_bg, ci_h_bg = compute_confidence_interval(int(b_df["top1_correct"].sum()), len(cohort_df))
        budget_records.append({
            "Budget (B)": b,
            "Top-1 (%)": round(b_metrics["top1_accuracy"] * 100, 2),
            "95% CI": f"[{ci_l_bg}, {ci_h_bg}]",
            "Top-3 (%)": round(b_metrics["top3_accuracy"] * 100, 2),
            "Macro-F1": round(b_metrics["f1_macro"], 4),
            "Weighted-F1": round(b_metrics["f1_weighted"], 4),
            "Avg Questions": round(b_metrics["average_questions"], 2),
            "Median Questions": round(b_metrics["median_questions"], 1),
            "Convergence (%)": round(b_metrics["convergence_rate"] * 100, 2),
            "Severe Miss (%)": round(b_metrics["severe_miss_rate"] * 100, 2),
        })

    budgets_df = pd.DataFrame(budget_records)
    budgets_df.to_csv(results_dir / "phase1_budgets_2500.csv", index=False)
    print("\n--- QUESTION BUDGET EVALUATION RESULTS ---")
    print(budgets_df.to_string(index=False))

    # -------------------------------------------------------------
    # EXPERIMENT 4: STATISTICAL TESTS & PER-PATHOLOGY RIGOR
    # -------------------------------------------------------------
    print("\n[6/6] Computing Statistical Significance (McNemar Paired Tests) & Per-Pathology Metrics...")
    
    # Paired McNemar Tests against Proposed (Full System)
    proposed_df = all_raw_dfs["proposed_info_gain_plus_red_flag"]
    y_true_list = proposed_df["ground_truth"].tolist()
    pred_proposed = proposed_df["predicted"].tolist()

    comparisons = [
        ("Chief Complaint Only", all_raw_dfs["chief_complaint_only"]["predicted"].tolist()),
        ("Random Selection", all_raw_dfs["random_selection"]["predicted"].tolist()),
        ("Differential Heuristic", all_raw_dfs["differential_heuristic"]["predicted"].tolist()),
        ("Ablation B (No Negatives)", all_raw_dfs["ablation_no_negatives"]["predicted"].tolist()),
        ("Ablation C (No Red Flag)", all_raw_dfs["information_gain_(unweighted)"]["predicted"].tolist()),
    ]

    stat_records = []
    for comp_name, comp_preds in comparisons:
        chi2, p_val = compute_mcnemar(y_true_list, pred_proposed, comp_preds)
        sig_str = "*** (p < 0.001)" if p_val < 0.001 else ("** (p < 0.01)" if p_val < 0.01 else ("* (p < 0.05)" if p_val < 0.05 else "n.s."))
        stat_records.append({
            "Comparison vs Proposed Full Model": comp_name,
            "McNemar Chi-Square": chi2,
            "p-value": f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}",
            "Significance": sig_str,
        })

    stats_df = pd.DataFrame(stat_records)
    stats_df.to_csv(results_dir / "phase1_statistical_tests_2500.csv", index=False)
    print("\n--- STATISTICAL SIGNIFICANCE (McNemar Tests vs Proposed Full Model) ---")
    print(stats_df.to_string(index=False))

    # Per-pathology Precision, Recall, F1
    unique_pathologies = sorted(list(set(y_true_list)))
    p_prec = precision_score(y_true_list, pred_proposed, labels=unique_pathologies, average=None, zero_division=0)
    p_rec = recall_score(y_true_list, pred_proposed, labels=unique_pathologies, average=None, zero_division=0)
    p_f1 = f1_score(y_true_list, pred_proposed, labels=unique_pathologies, average=None, zero_division=0)
    p_support = [sum(1 for y in y_true_list if y == p) for p in unique_pathologies]

    pathology_records = []
    for p, prec, rec, f1, sup in zip(unique_pathologies, p_prec, p_rec, p_f1, p_support):
        cond_meta = decoder.decode_condition(p)
        sev = cond_meta.get("severity", 3)
        pathology_records.append({
            "Pathology": p,
            "Severity": sev,
            "Support": sup,
            "Precision (%)": round(float(prec) * 100, 2),
            "Recall (%)": round(float(rec) * 100, 2),
            "F1-Score": round(float(f1), 4),
        })

    per_pathology_df = pd.DataFrame(pathology_records).sort_values(by="F1-Score", ascending=True)
    per_pathology_df.to_csv(results_dir / "phase1_per_pathology_2500.csv", index=False)

    # Top confused pairs
    conf_mat = confusion_matrix(y_true_list, pred_proposed, labels=unique_pathologies)
    confusion_pairs = []
    for i, true_p in enumerate(unique_pathologies):
        for j, pred_p in enumerate(unique_pathologies):
            if i != j and conf_mat[i, j] > 0:
                confusion_pairs.append({
                    "True Pathology": true_p,
                    "Predicted Pathology": pred_p,
                    "Error Count": int(conf_mat[i, j]),
                })
    top_confused_df = pd.DataFrame(confusion_pairs).sort_values(by="Error Count", ascending=False).head(10)
    top_confused_df.to_csv(results_dir / "phase1_top_confusions_2500.csv", index=False)
    print("\n--- TOP 10 CONFUSED PATHOLOGY PAIRS ---")
    print(top_confused_df.to_string(index=False))

    # Save summary JSON
    summary_data = {
        "dataset": "DDXPlus (CC-BY 4.0)",
        "cohort_size": len(cohort_df),
        "random_seed": 42,
        "n_pathologies": len(unique_pathologies),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_platform": sys.platform,
        "python_version": sys.version,
    }
    with open(results_dir / "phase1_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n==============================================================")
    print("  PHASE 1 COMPLETE: All CSV, JSON, and Metrics Persisted.")
    print("==============================================================")


if __name__ == "__main__":
    main()

