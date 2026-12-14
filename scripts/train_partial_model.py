"""
Train Diagnostic Model with Partial Evidence Augmentation (Step 2)
==================================================================
Trains the tri-state DiagnosticEngine on official release_train_patients
with 4 partial evidence augmentations per patient record:
- Version 1: Chief complaint only (others unknown)
- Version 2: Early intake (subset confirmed + 1-3 denied symptoms)
- Version 3: Mid-late intake (larger subset confirmed + 2-4 denied symptoms)
- Version 4: Complete profile with confirmed + unassociated denied symptoms

Evaluates on release_validate_patients and saves to models/diagnostic_model.joblib.
"""

import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine


def main():
    print("=== Step 2: Training Partial Evidence Diagnostic Model ===", flush=True)
    t0 = time.time()

    train_path = Path("data/raw/release_train_patients.csv")
    val_path = Path("data/raw/release_validate_patients.csv")
    test_path = Path("data/raw/release_test_patients.csv")

    n_train = 50000
    n_val = 12000

    print(f"Loading {n_train:,} training records from {train_path}...", flush=True)
    train_df = pd.read_csv(train_path, nrows=n_train)
    print(f"Loading {n_val:,} validation records from {val_path}...", flush=True)
    val_df = pd.read_csv(val_path, nrows=n_val)

    decoder = DDXPlusDecoder(
        evidences_path="data/raw/release_evidences.json",
        conditions_path="data/raw/release_conditions.json",
    )
    engine = DiagnosticEngine(decoder=decoder)

    print("Fitting model with partial evidence augmentation (4 variations per record)...", flush=True)
    fit_metrics = engine.fit(
        train_df=train_df,
        val_df=val_df,
        max_iter=80,
        tol=1e-3,
        augment_partial=True,
        random_state=42,
    )

    print("\n--- Validation Performance (Full Evidence) ---", flush=True)
    print(f"Top-1 Accuracy:    {fit_metrics['top1_accuracy'] * 100:.2f}%", flush=True)
    print(f"Top-3 Accuracy:    {fit_metrics['top3_accuracy'] * 100:.2f}%", flush=True)
    print(f"Top-5 Accuracy:    {fit_metrics['top5_accuracy'] * 100:.2f}%", flush=True)
    print(f"Macro F1-Score:    {fit_metrics['f1_macro']:.4f}", flush=True)
    print(f"Total Train Rows:  {fit_metrics['train_samples']:,}", flush=True)
    print(f"Feature Dimension: {engine.feature_dim}", flush=True)

    # Partial evidence evaluation on validation set: chief complaint only
    print("\n--- Validation Performance (Chief Complaint Only) ---", flush=True)
    val_cc_preds = []
    val_cc_probs = []
    val_y = engine.label_encoder.transform(val_df["PATHOLOGY"].values)
    for _, row in val_df.iterrows():
        evs = row["EVIDENCES"]
        if isinstance(evs, str):
            import ast
            evs = ast.literal_eval(evs)
        cc = [row.get("INITIAL_EVIDENCE")] if "INITIAL_EVIDENCE" in row and pd.notna(row["INITIAL_EVIDENCE"]) else (evs[:1] if evs else [])
        p_map = engine.predict_proba(confirmed_symptoms=cc, age=row["AGE"], sex=row["SEX"])
        p_vec = [p_map[c] for c in engine.label_encoder.classes_]
        val_cc_probs.append(p_vec)
        val_cc_preds.append(engine.label_encoder.classes_[np.argmax(p_vec)])

    from sklearn.metrics import accuracy_score, top_k_accuracy_score
    top1_cc = accuracy_score(val_y, engine.label_encoder.transform(val_cc_preds))
    top3_cc = top_k_accuracy_score(val_y, val_cc_probs, k=min(3, len(engine.label_encoder.classes_)))
    top5_cc = top_k_accuracy_score(val_y, val_cc_probs, k=min(5, len(engine.label_encoder.classes_)))
    print(f"Chief Complaint Top-1: {top1_cc * 100:.2f}%", flush=True)
    print(f"Chief Complaint Top-3: {top3_cc * 100:.2f}%", flush=True)
    print(f"Chief Complaint Top-5: {top5_cc * 100:.2f}%", flush=True)

    # Save trained model bundle
    save_path = Path("models/diagnostic_model.joblib")
    print(f"\nSaving model bundle to {save_path}...", flush=True)
    engine.save(save_path)
    print(f"Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
