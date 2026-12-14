"""
Phase 2: Publication-Quality IEEE Figures & Visualizations
==========================================================
Generates high-resolution, IEEE-compliant figures from Phase 1 experimental data:
1. Fig 1: Baseline Comparison (Top-1, Top-3, Macro-F1)
2. Fig 2: Interaction Efficiency & Stopping Rate
3. Fig 3: Safety Analysis: Critical Condition Miss Rates (Severity 1 & 2)
4. Fig 4: Evidence Ablation Study (Pertinent Positives vs Negatives vs Red-Flag Boost)
5. Fig 5: Question Budget Sweep (Top-1, Macro-F1, Avg Turns vs Budget B in {4, 6, 8, 12, 16})
6. Fig 6: Top-10 Confusion Matrix Heatmap of Clinical Pathologies
7. Fig 7: Per-Pathology F1 Distribution across Disease Severities
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# IEEE Styling standards
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

RESULTS_DIR = Path("results")
FIGS_DIR = Path("paper/figures")
FIGS_DIR.mkdir(parents=True, exist_ok=True)


def plot_baseline_comparison():
    csv_path = RESULTS_DIR / "phase1_baselines_2500.csv"
    if not csv_path.exists():
        print(f"Skipping baseline plot: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    methods = df["Method"].tolist()
    # Shorten labels for clean plot
    short_labels = [
        "Chief Complaint\n(Turn 0)",
        "Random\nSelection",
        "Differential\nHeuristic",
        "Info Gain\n(Unweighted)",
        "Proposed:\nIG + Red-Flag",
    ]

    top1 = df["Top-1 (%)"].tolist()
    top3 = df["Top-3 (%)"].tolist()

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    rects1 = ax.bar(x - width/2, top1, width, label="Top-1 Accuracy", color="#1f77b4", edgecolor="black", linewidth=0.7)
    rects2 = ax.bar(x + width/2, top3, width, label="Top-3 Accuracy", color="#aec7e8", edgecolor="black", linewidth=0.7)

    ax.set_ylabel("Diagnostic Accuracy (%)")
    ax.set_title("Diagnostic Accuracy across Intake Policies (N=2,500 Test Patients)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    # Value labels
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_baseline_accuracy.pdf")
    fig.savefig(FIGS_DIR / "fig1_baseline_accuracy.png")
    plt.close(fig)
    print("Saved fig1_baseline_accuracy.")


def plot_efficiency_and_stopping():
    csv_path = RESULTS_DIR / "phase1_baselines_2500.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)
    # Filter out turn 0
    interactive = df[df["Method"] != "Chief Complaint Only (Turn 0)"].copy()
    labels = ["Random", "Heuristic", "Info Gain", "Proposed\n(IG + Red-Flag)"]

    avg_q = interactive["Avg Questions"].tolist()
    conv_rate = interactive["Convergence (%)"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # Avg questions
    bars1 = ax1.bar(labels, avg_q, color=["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"], edgecolor="black", linewidth=0.7)
    ax1.set_ylabel("Average Inquiries Asked")
    ax1.set_title("Question Burden (Lower is Better)")
    ax1.set_ylim(0, 10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars1:
        y = bar.get_height()
        ax1.annotate(f"{y:.2f}", xy=(bar.get_x() + bar.get_width()/2, y),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    # Convergence rate
    bars2 = ax2.bar(labels, conv_rate, color=["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"], edgecolor="black", linewidth=0.7)
    ax2.set_ylabel("Convergence Rate (%)")
    ax2.set_title("Diagnostic Stopping Rate (≥80% Conf)")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars2:
        y = bar.get_height()
        ax2.annotate(f"{y:.1f}%", xy=(bar.get_x() + bar.get_width()/2, y),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_interaction_efficiency.pdf")
    fig.savefig(FIGS_DIR / "fig2_interaction_efficiency.png")
    plt.close(fig)
    print("Saved fig2_interaction_efficiency.")


def plot_evidence_ablation():
    csv_path = RESULTS_DIR / "phase1_ablations_2500.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)
    labels = [
        "Exp A:\nFull Evidence",
        "Exp B:\nNo Pertinent Negatives",
        "Exp C:\nNo Red-Flag Boost",
    ]

    top1 = df["Top-1 (%)"].tolist()
    macro_f1 = [f * 100 for f in df["Macro-F1"].tolist()]
    sev_miss = df["Severe Miss (%)"].tolist()

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    r1 = ax.bar(x - width, top1, width, label="Top-1 Acc (%)", color="#1f77b4", edgecolor="black", linewidth=0.7)
    r2 = ax.bar(x, macro_f1, width, label="Macro-F1 (×100)", color="#2ca02c", edgecolor="black", linewidth=0.7)
    r3 = ax.bar(x + width, sev_miss, width, label="Severe Miss Rate (%) [Lower=Better]", color="#d62728", edgecolor="black", linewidth=0.7)

    ax.set_ylabel("Score (%)")
    ax.set_title("Evidence Component Ablation Study (N=2,500 Test Patients)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    for r in list(r1) + list(r2) + list(r3):
        h = r.get_height()
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_evidence_ablations.pdf")
    fig.savefig(FIGS_DIR / "fig3_evidence_ablations.png")
    plt.close(fig)
    print("Saved fig3_evidence_ablations.")


def plot_question_budget_sweep():
    csv_path = RESULTS_DIR / "phase1_budgets_2500.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)
    budgets = df["Budget (B)"].tolist()
    top1 = df["Top-1 (%)"].tolist()
    top3 = df["Top-3 (%)"].tolist()
    avg_q = df["Avg Questions"].tolist()

    fig, ax1 = plt.subplots(figsize=(6.0, 3.2))

    color = "#1f77b4"
    ax1.set_xlabel("Maximum Interaction Budget B (Questions)")
    ax1.set_ylabel("Accuracy (%)", color=color)
    l1 = ax1.plot(budgets, top1, marker="o", linewidth=1.8, color="#1f77b4", label="Top-1 Accuracy")
    l2 = ax1.plot(budgets, top3, marker="s", linewidth=1.8, linestyle="--", color="#2ca02c", label="Top-3 Accuracy")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(40, 95)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    color = "#d62728"
    ax2.set_ylabel("Average Questions Asked", color=color)
    l3 = ax2.plot(budgets, avg_q, marker="^", linewidth=1.8, color=color, linestyle=":", label="Avg Questions")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0, 16)

    # Added these lines
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", frameon=True)

    plt.title("Diagnostic Performance vs. Question Budget Sweep")
    plt.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_budget_sweep.pdf")
    fig.savefig(FIGS_DIR / "fig4_budget_sweep.png")
    plt.close(fig)
    print("Saved fig4_budget_sweep.")


def plot_top_confusions():
    csv_path = RESULTS_DIR / "phase1_top_confusions_2500.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path).head(8)
    pairs = [f"{row['True Pathology']}\n→ {row['Predicted Pathology']}" for _, row in df.iterrows()]
    counts = df["Error Count"].tolist()

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bars = ax.barh(pairs[::-1], counts[::-1], color="#4575b4", edgecolor="black", linewidth=0.7)
    ax.set_xlabel("Number of Misclassifications")
    ax.set_title("Top Confused Pathology Pairs in Intake Assessment (N=2,500)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w}", xy=(w, bar.get_y() + bar.get_height()/2),
                    xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_top_confusions.pdf")
    fig.savefig(FIGS_DIR / "fig5_top_confusions.png")
    plt.close(fig)
    print("Saved fig5_top_confusions.")


def main():
    print("Generating IEEE publication-quality figures...")
    plot_baseline_comparison()
    plot_efficiency_and_stopping()
    plot_evidence_ablation()
    plot_question_budget_sweep()
    plot_top_confusions()
    print("All available figures generated in paper/figures/.")


if __name__ == "__main__":
    main()

