"""
Benchmark Experiment Runner (Step 4)
====================================
Compares three patient intake policies on identical test patients:
1. Random Question Selection
2. Old Heuristic Question Selection
3. Information Gain Question Selection (with Red-Flag Priority)

Generates:
- results/simulation_results.csv
- results/comparison_results.csv
- results/accuracy_vs_questions.png
- results/average_questions.png
- results/convergence_rate.png
- results/severity_misses.png
"""

import os
import sys
import time
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import IntakeAgent
from src.evaluate import evaluate_policy_on_cohort


def run_benchmark(n_patients: int = 500, max_turns: int = 10, confidence_threshold: float = 0.80):
    print("=" * 65)
    print("      AGENTIC INTAKE POLICY BENCHMARK & COMPARISON")
    print("=" * 65)

    test_path = Path("data/raw/release_test_patients.csv")
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found at {test_path}")

    print(f"\n[1/4] Loading {n_patients:,} test patients from {test_path}...", flush=True)
    test_df = pd.read_csv(test_path, nrows=n_patients)

    print("[2/4] Initializing Decoder and Trained Diagnostic Engine...", flush=True)
    decoder = DDXPlusDecoder(
        evidences_path="data/raw/release_evidences.json",
        conditions_path="data/raw/release_conditions.json",
    )
    engine = DiagnosticEngine(
        decoder=decoder,
        model_path="models/diagnostic_model.joblib",
    )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    policies = [
        ("Random", "random", False),
        ("Old Heuristic", "heuristic", False),
        ("Information Gain", "information_gain", False),
        ("Info Gain + Red Flag", "information_gain", True),
    ]

    all_sim_dfs = []
    comparison_records = []
    trajectories = {}

    print("\n[3/4] Running Simulations across Policies...", flush=True)
    for display_name, pol_code, red_flag_boost in policies:
        print(f"\n---> Evaluating Policy: {display_name} (boost={red_flag_boost})...", flush=True)
        agent = IntakeAgent(
            engine=engine,
            decoder=decoder,
            use_red_flag_boost=red_flag_boost,
            question_policy=pol_code,
        )
        sim_df, metrics = evaluate_policy_on_cohort(
            agent=agent,
            cohort_df=test_df,
            policy=pol_code,
            max_turns=max_turns,
            confidence_threshold=confidence_threshold,
            verbose=False,
        )
        sim_df["display_policy"] = display_name
        all_sim_dfs.append(sim_df)

        comparison_records.append({
            "Policy": display_name,
            "Top-1 Accuracy (%)": round(metrics["top1_accuracy"] * 100, 2),
            "Top-3 Accuracy (%)": round(metrics["top3_accuracy"] * 100, 2),
            "Avg Questions Asked": round(metrics["average_questions"], 2),
            "Median Questions": round(metrics["median_questions"], 1),
            "Convergence Rate (%)": round(metrics["convergence_rate"] * 100, 2),
            "Severe Cases (Sev 1-2)": metrics["total_severe_cases"],
            "Severe Misses": metrics["severe_misses"],
            "Severe Miss Rate (%)": round(metrics["severe_miss_rate"] * 100, 2),
            "Time (s)": metrics["elapsed_seconds"],
        })
        trajectories[display_name] = metrics["trajectory"]
        print(f"     Top-1 Accuracy:    {metrics['top1_accuracy']*100:.2f}%")
        print(f"     Avg Questions:     {metrics['average_questions']:.2f}")
        print(f"     Convergence Rate:  {metrics['convergence_rate']*100:.2f}%")
        print(f"     Severe Miss Rate:  {metrics['severe_miss_rate']*100:.2f}% ({metrics['severe_misses']}/{metrics['total_severe_cases']})")

    # Combine and save simulation results
    combined_sim_df = pd.concat(all_sim_dfs, ignore_index=True)
    sim_csv_path = results_dir / "simulation_results.csv"
    combined_sim_df.to_csv(sim_csv_path, index=False)
    print(f"\n[4/4] Saved simulation records to {sim_csv_path}")

    # Save comparison table
    comp_df = pd.DataFrame(comparison_records)
    comp_csv_path = results_dir / "comparison_results.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"Saved comparison summary to {comp_csv_path}")

    # Generate plots
    sns.set_theme(style="whitegrid", font_scale=1.1)
    colors = ["#9E9E9E", "#FF9800", "#2196F3", "#4CAF50"]

    # Graph 1: Accuracy vs Number of Questions
    plt.figure(figsize=(9, 5.5))
    turns = list(range(1, max_turns + 1))
    for idx, (display_name, _, _) in enumerate(policies):
        accs = [trajectories[display_name][t] * 100 for t in turns]
        plt.plot(turns, accs, marker="o", linewidth=2.5, label=display_name, color=colors[idx])
    plt.title("Diagnostic Accuracy vs. Number of Questions Asked", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Number of Questions Asked (Turns)", fontsize=12)
    plt.ylabel("Top-1 Diagnostic Accuracy (%)", fontsize=12)
    plt.xticks(turns)
    plt.ylim(0, 105)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plot1_path = results_dir / "accuracy_vs_questions.png"
    plt.savefig(plot1_path, dpi=300)
    plt.close()
    print(f"Generated plot: {plot1_path}")

    # Graph 2: Average Questions Asked
    plt.figure(figsize=(8, 5))
    policy_names = comp_df["Policy"]
    avg_q = comp_df["Avg Questions Asked"]
    bars = plt.bar(policy_names, avg_q, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontweight="bold")
    plt.title("Average Questions to Reach Diagnostic Stopping Condition", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Question Selection Policy", fontsize=12)
    plt.ylabel("Average Questions Asked", fontsize=12)
    plt.ylim(0, max_turns + 1)
    plt.tight_layout()
    plot2_path = results_dir / "average_questions.png"
    plt.savefig(plot2_path, dpi=300)
    plt.close()
    print(f"Generated plot: {plot2_path}")

    # Graph 3: Convergence Rate (%)
    plt.figure(figsize=(8, 5))
    conv_rates = comp_df["Convergence Rate (%)"]
    bars = plt.bar(policy_names, conv_rates, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    plt.title("Diagnostic Convergence Rate (% Meeting Confidence Threshold)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Question Selection Policy", fontsize=12)
    plt.ylabel("Convergence Rate (%)", fontsize=12)
    plt.ylim(0, 110)
    plt.tight_layout()
    plot3_path = results_dir / "convergence_rate.png"
    plt.savefig(plot3_path, dpi=300)
    plt.close()
    print(f"Generated plot: {plot3_path}")

    # Graph 4: Severity 1 and 2 Misses
    plt.figure(figsize=(8, 5))
    miss_rates = comp_df["Severe Miss Rate (%)"]
    bars = plt.bar(policy_names, miss_rates, color=["#E53935", "#FB8C00", "#1E88E5", "#43A047"], width=0.55, edgecolor="black", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
    plt.title("Clinical Safety: Miss Rate on Critical Cases (Severity 1 & 2)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Question Selection Policy", fontsize=12)
    plt.ylabel("Severe Condition Miss Rate (%)", fontsize=12)
    plt.ylim(0, max(miss_rates.max() + 10, 20))
    plt.tight_layout()
    plot4_path = results_dir / "severity_misses.png"
    plt.savefig(plot4_path, dpi=300)
    plt.close()
    print(f"Generated plot: {plot4_path}")

    print("\n" + "=" * 65)
    print("           BENCHMARK EXPERIMENTS COMPLETE")
    print("=" * 65)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    run_benchmark(n_patients=n)

