"""
Review-2 Multi-Agent Pipeline Evaluation & Poster Figure Generator
==================================================================
Evaluates the current 50k-trained tri-state DiagnosticEngine and multi-agent
DiagnosticPipeline on unseen records from `data/raw/release_test_patients.csv`:
  1. Chief Complaint Only (Turn 0 baseline)
  2. Pairwise / Frequency Heuristic Intake
  3. Gated EIG Intake (No Critical Referral Guardrail)
  4. Proposed Review-2 Pipeline (Gated EIG + Red-Flag Boost + Consultation +
     Guarded Referral + Grounded Explainer)

Exports:
  - results/review2_metrics.csv
  - results/review2_summary.json
  - results/poster_figures/fig_review2_architecture.{png,pdf}
  - results/poster_figures/fig_review2_comparison.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import IntakeAgent, PatientSimulator
from src.pipeline import DiagnosticPipeline
from src.schemas import CareDestination, map_severity_to_triage


def evaluate_turn0(
    engine: DiagnosticEngine,
    decoder: DDXPlusDecoder,
    cohort_df: pd.DataFrame,
) -> Dict[str, Any]:
    top1_hits, top3_hits, urg_hits = [], [], []
    y_dest_true, y_dest_pred = [], []
    crit_total, crit_undertriage = 0, 0

    for _, row in cohort_df.iterrows():
        sim = PatientSimulator(row, decoder=decoder)
        gt = sim.pathology
        gt_sev = int(decoder.decode_condition(gt).get("severity") or 4)
        gt_triage = map_severity_to_triage(gt_sev)

        init_tok = [sim.initial_evidence] if sim.initial_evidence else []
        diff = engine.get_differential(
            confirmed_symptoms=init_tok,
            denied_symptoms=set(),
            age=sim.age,
            sex=sim.sex,
            top_k=3,
        )
        pred = diff[0]["condition"] if diff else "Unknown"
        pred_sev = int(diff[0]["severity"]) if diff else 4
        pred_triage = map_severity_to_triage(pred_sev)

        top1_hits.append(pred == gt)
        top3_hits.append(gt in [d["condition"] for d in diff[:3]])
        urg_hits.append(pred_triage["urgency"].value == gt_triage["urgency"].value)
        y_dest_true.append(gt_triage["destination"].value)
        y_dest_pred.append(pred_triage["destination"].value)

        if gt_sev in (1, 2):
            crit_total += 1
            if pred_triage["destination"] != CareDestination.ER:
                crit_undertriage += 1

    return {
        "Method": "Chief Complaint Only (Turn 0)",
        "Top-1 (%)": round(float(np.mean(top1_hits)) * 100, 2),
        "Top-3 (%)": round(float(np.mean(top3_hits)) * 100, 2),
        "Urgency Acc (%)": round(float(np.mean(urg_hits)) * 100, 2),
        "Referral Macro-F1": round(float(f1_score(y_dest_true, y_dest_pred, average="macro", zero_division=0)), 4),
        "Critical Under-Triage (%)": round((crit_undertriage / crit_total) * 100, 2) if crit_total else 0.0,
        "Avg Questions": 0.0,
        "Faithfulness (%)": 100.0,
    }


def evaluate_intake_mode(
    label: str,
    pipeline: DiagnosticPipeline,
    cohort_df: pd.DataFrame,
    confidence_threshold: float,
    max_turns: int,
    apply_guardrail: bool = True,
) -> Dict[str, Any]:
    top1_hits, top3_hits, urg_hits, turns_list, faith_list = [], [], [], [], []
    y_dest_true, y_dest_pred = [], []
    crit_total, crit_undertriage = 0, 0

    for idx, (_, row) in enumerate(cohort_df.iterrows()):
        sim = PatientSimulator(row, decoder=pipeline.decoder)
        gt = sim.pathology
        gt_sev = int(pipeline.decoder.decode_condition(gt).get("severity") or 4)
        gt_triage = map_severity_to_triage(gt_sev)

        state = pipeline.run_patient(
            patient_sim=sim,
            confidence_threshold=confidence_threshold,
            max_turns=max_turns,
            patient_id=f"EVAL-{idx:04d}",
        )
        diff = state.consultation.fused_differential if state.consultation else []
        pred = state.consultation.top_diagnosis if state.consultation else "Unknown"

        if apply_guardrail and state.referral is not None:
            pred_urg = state.referral.urgency.value
            pred_dest = state.referral.destination
        else:
            top_sev = int(diff[0].severity) if diff else 4
            raw_triage = map_severity_to_triage(top_sev)
            pred_urg = raw_triage["urgency"].value
            pred_dest = raw_triage["destination"]

        top1_hits.append(pred == gt)
        top3_hits.append(gt in [d.condition for d in diff[:3]])
        urg_hits.append(pred_urg == gt_triage["urgency"].value)
        y_dest_true.append(gt_triage["destination"].value)
        y_dest_pred.append(pred_dest.value)
        turns_list.append(state.turn)
        faith_list.append(state.explanation.faithfulness_score if state.explanation else 1.0)

        if gt_sev in (1, 2):
            crit_total += 1
            if pred_dest != CareDestination.ER:
                crit_undertriage += 1

    return {
        "Method": label,
        "Top-1 (%)": round(float(np.mean(top1_hits)) * 100, 2),
        "Top-3 (%)": round(float(np.mean(top3_hits)) * 100, 2),
        "Urgency Acc (%)": round(float(np.mean(urg_hits)) * 100, 2),
        "Referral Macro-F1": round(float(f1_score(y_dest_true, y_dest_pred, average="macro", zero_division=0)), 4),
        "Critical Under-Triage (%)": round((crit_undertriage / crit_total) * 100, 2) if crit_total else 0.0,
        "Avg Questions": round(float(np.mean(turns_list)), 2),
        "Faithfulness (%)": round(float(np.mean(faith_list)) * 100, 2),
    }


def render_architecture_figure(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, sub, bg, border):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.4",
            edgecolor=border, facecolor=bg, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=7.3, color="#334155")

    box(2, 58, 16, 28, "1. Patient Input", "Age, Sex,\nChief Complaint", "#eef2f6", "#475569")
    box(22, 58, 20, 28, "2. Intake Agent", "Gated EIG Selection\n1,002-D Tri-State", "#e6f4f1", "#0f766e")
    box(46, 58, 22, 28, "3. Consultation", "GP + Specialist + ML\nFused Differential", "#e8eef7", "#1e3a8a")
    box(72, 58, 13, 28, "4. Referral", "Urgency +\nER/Spec/GP/Home", "#fdecec", "#b91c1c")
    box(88, 58, 10, 28, "5. Explain", "Grounded\nReport", "#fef6e6", "#b45309")

    box(10, 14, 86, 24, "Shared PipelineState + Chronological Audit Log (Pydantic Schemas)",
        "Records every question, pertinent negative, specialist opinion, referral guardrail, and evidence-code citation.\n"
        "Safety Guardrail: Prevents Severity 1-2 under-triage  |  Explainer Check: Cites only observed session codes.",
        "#f8fafc", "#64748b")

    arrow = dict(arrowstyle="-|>", lw=1.4, color="#1e293b", mutation_scale=11)
    for x1, x2 in [(18, 22), (42, 46), (68, 72), (85, 88)]:
        ax.annotate("", xy=(x2, 72), xytext=(x1, 72), arrowprops=arrow)

    # Confidence loop back from Consultation -> Intake
    ax.annotate(
        "",
        xy=(32, 86),
        xytext=(57, 86),
        arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#b91c1c", connectionstyle="arc3,rad=0.25", mutation_scale=11),
    )
    ax.text(44.5, 95, "confidence < τ → ask next EIG question", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#b91c1c")

    for cx in [32, 57, 78.5, 93]:
        ax.annotate("", xy=(cx, 38), xytext=(cx, 58),
                    arrowprops=dict(arrowstyle="<->", lw=1.0, color="#64748b", ls="--", mutation_scale=9))

    plt.tight_layout()
    fig.savefig(out_dir / "fig_review2_architecture.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_review2_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def render_comparison_figure(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)

    short_names = ["Turn-0\n(Chief Compl.)", "Heuristic\nIntake", "Gated EIG\n(No Guardrail)", "Proposed\nPipeline"]
    x = np.arange(len(metrics_df))
    w = 0.26

    ax1.bar(x - w, metrics_df["Top-1 (%)"], width=w, label="Top-1 Diag (%)", color="#1e3a8a")
    ax1.bar(x, metrics_df["Top-3 (%)"], width=w, label="Top-3 Diag (%)", color="#0f766e")
    ax1.bar(x + w, metrics_df["Urgency Acc (%)"], width=w, label="Urgency Acc (%)", color="#d97706")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)", fontsize=9)
    ax1.set_title("Diagnostic & Urgency Accuracy", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5, loc="upper left", ncol=3, frameon=True)

    bars = ax2.bar(x, metrics_df["Critical Under-Triage (%)"], width=0.5, color=["#94a3b8", "#f59e0b", "#ef4444", "#0f766e"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8)
    ax2.set_ylim(0, max(35.0, float(metrics_df["Critical Under-Triage (%)"].max()) * 1.25))
    ax2.set_ylabel("Critical Under-Triage Rate (%)", fontsize=9)
    ax2.set_title("Safety: Critical Under-Triage (Lower is Better)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_review2_comparison.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_review2_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Review-2 pipeline and render poster figures.")
    parser.add_argument("--n-patients", type=int, default=500, help="Number of unseen test patients to evaluate")
    parser.add_argument("--max-turns", type=int, default=10, help="Max intake turns")
    parser.add_argument("--tau", type=float, default=0.80, help="Confidence threshold")
    parser.add_argument("--use-llm", action="store_true", help="Enable OpenAI LLM calls (requires OPENAI_API_KEY)")
    args = parser.parse_args()

    t0 = time.time()
    decoder = DDXPlusDecoder(
        evidences_path="data/raw/release_evidences.json",
        conditions_path="data/raw/release_conditions.json",
    )
    engine = DiagnosticEngine(decoder=decoder, model_path="models/diagnostic_model.joblib")

    test_df = pd.read_csv("data/raw/release_test_patients.csv")
    cohort_df = test_df.sample(n=args.n_patients, random_state=42).reset_index(drop=True)
    print(f"Loaded N={len(cohort_df)} unseen test patients from release_test_patients.csv.", flush=True)

    rows: List[Dict[str, Any]] = []
    print("[1/4] Evaluating Turn-0 Chief Complaint Only...", flush=True)
    rows.append(evaluate_turn0(engine, decoder, cohort_df))

    print("[2/4] Evaluating Heuristic Intake...", flush=True)
    p_heur = DiagnosticPipeline(
        decoder=decoder,
        engine=engine,
        intake_agent=IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=False, question_policy="heuristic", use_prerequisite_gating=False),
        use_llm=args.use_llm,
    )
    rows.append(evaluate_intake_mode("Heuristic Intake", p_heur, cohort_df, args.tau, args.max_turns, apply_guardrail=False))

    print("[3/4] Evaluating Gated EIG (No Critical Guardrail)...", flush=True)
    p_eig = DiagnosticPipeline(
        decoder=decoder,
        engine=engine,
        intake_agent=IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=False, question_policy="information_gain", use_prerequisite_gating=True),
        use_llm=args.use_llm,
    )
    rows.append(evaluate_intake_mode("Gated EIG (No Guardrail)", p_eig, cohort_df, args.tau, args.max_turns, apply_guardrail=False))

    print("[4/4] Evaluating Proposed Review-2 Pipeline...", flush=True)
    p_prop = DiagnosticPipeline(
        decoder=decoder,
        engine=engine,
        intake_agent=IntakeAgent(engine=engine, decoder=decoder, use_red_flag_boost=True, question_policy="information_gain", use_prerequisite_gating=True),
        use_llm=args.use_llm,
    )
    rows.append(evaluate_intake_mode("Proposed Review-2 Pipeline", p_prop, cohort_df, args.tau, args.max_turns, apply_guardrail=True))

    metrics_df = pd.DataFrame(rows)
    results_dir = Path("results")
    figs_dir = results_dir / "poster_figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(results_dir / "review2_metrics.csv", index=False)
    with open(results_dir / "review2_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_test_patients": len(cohort_df),
                "max_turns": args.max_turns,
                "confidence_threshold": args.tau,
                "use_llm": args.use_llm,
                "elapsed_seconds": round(time.time() - t0, 2),
                "results": rows,
            },
            f,
            indent=2,
        )

    render_architecture_figure(figs_dir)
    render_comparison_figure(metrics_df, figs_dir)

    print("\n=== REVIEW-2 PIPELINE EVALUATION RESULTS ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics + poster figures to {figs_dir} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

