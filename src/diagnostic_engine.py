"""
Diagnostic Engine Baseline & Differential Diagnosis Engine
==========================================================
Provides real-time multi-class diagnostic inference and differential diagnosis
ranking across the 49 DDXPlus pathologies.

Capable of evaluating:
- Partial evidence (initial chief complaint only)
- Dynamic incremental evidence as a multi-turn intake agent asks questions
- Complete evidence profiles
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    top_k_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.decoder import DDXPlusDecoder


class DiagnosticEngine:
    """
    Probabilistic diagnostic inference engine for DDXPlus conditions.
    """

    def __init__(
        self,
        decoder: Optional[DDXPlusDecoder] = None,
        model_path: Optional[Union[str, Path]] = None,
    ):
        self.decoder = decoder or DDXPlusDecoder()
        self.classifier: Optional[LogisticRegression] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.vocab: List[str] = []
        self.token_to_idx: Dict[str, int] = {}
        self.code_to_vocab_indices: Dict[str, List[int]] = {}
        self.is_trained: bool = False
        self.weights: Optional[np.ndarray] = None
        self.bias: Optional[np.ndarray] = None

        if model_path and Path(model_path).exists():
            self.load(model_path)

    def _build_code_to_vocab_indices(self) -> None:
        """Pre-indexes tokens and base codes to vocab indices for O(1) feature vector building."""
        mapping: Dict[str, List[int]] = {}
        for token, idx in self.token_to_idx.items():
            if token not in mapping:
                mapping[token] = []
            mapping[token].append(idx)
            base = token.split("_@_")[0]
            if base != token:
                if base not in mapping:
                    mapping[base] = []
                mapping[base].append(idx)
        self.code_to_vocab_indices = mapping

    @property
    def feature_dim(self) -> int:
        """
        Total number of input features:
        - 2 demographic features (Age / 100, Sex)
        - len(vocab) confirmed symptom features (1 if confirmed, 0 otherwise)
        - len(vocab) denied symptom features (1 if denied, 0 otherwise)
        Unknown symptoms have 0 in both channels.
        """
        return 2 + 2 * len(self.vocab)

    def build_feature_vector(
        self,
        age: Union[int, float] = 0,
        sex: str = "M",
        confirmed_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        denied_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        *args,
        **kwargs,
    ) -> np.ndarray:
        """
        Converts patient age, sex, confirmed symptoms, and denied symptoms into
        a tri-state normalized feature vector:
        - Confirmed: 1 in confirmed channel, 0 in denied channel
        - Denied: 0 in confirmed channel, 1 in denied channel
        - Unknown: 0 in both channels
        """
        # Support positional legacy calling: build_feature_vector(evidences, age, sex, ...)
        if isinstance(age, (list, set)) or (isinstance(age, str) and (age.startswith("[") or age.startswith("E_"))):
            evidences = age
            actual_age = sex if isinstance(sex, (int, float)) else (args[0] if len(args) > 0 else 0)
            actual_sex = args[1] if len(args) > 1 else (args[0] if len(args) > 0 and isinstance(args[0], str) else "M")
            confirmed_symptoms = evidences
            denied_symptoms = kwargs.get("denied_symptoms", args[2] if len(args) > 2 else None)
            age = actual_age
            sex = actual_sex
        elif "evidences" in kwargs:
            confirmed_symptoms = kwargs["evidences"]

        # Parse confirmed symptoms
        if isinstance(confirmed_symptoms, str):
            try:
                conf_list = ast.literal_eval(confirmed_symptoms)
            except Exception:
                conf_list = [confirmed_symptoms]
        elif confirmed_symptoms is not None:
            conf_list = list(confirmed_symptoms)
        else:
            conf_list = []

        # Parse denied symptoms
        if isinstance(denied_symptoms, str):
            try:
                den_list = ast.literal_eval(denied_symptoms)
            except Exception:
                den_list = [denied_symptoms]
        elif denied_symptoms is not None:
            den_list = list(denied_symptoms)
        else:
            den_list = []

        vec = np.zeros(self.feature_dim, dtype=np.float32)
        # Normalized age [0, 1]
        vec[0] = float(age) / 100.0
        # Biological sex (M = 1.0, F/other = 0.0)
        vec[1] = 1.0 if str(sex).upper() == "M" else 0.0

        v_len = len(self.vocab)
        if v_len == 0:
            return vec

        # 1. Confirmed symptoms channel: indices [2, 2 + v_len)
        for token in conf_list:
            idx = self.token_to_idx.get(str(token))
            if idx is not None:
                vec[2 + idx] = 1.0

        # 2. Denied symptoms channel: indices [2 + v_len, 2 + 2 * v_len)
        for d in den_list:
            d_str = str(d)
            if self.code_to_vocab_indices:
                for idx in self.code_to_vocab_indices.get(d_str, []):
                    vec[2 + v_len + idx] = 1.0
            else:
                idx = self.token_to_idx.get(d_str)
                if idx is not None:
                    vec[2 + v_len + idx] = 1.0
                prefix = f"{d_str}_@_"
                for tok_str, tok_idx in self.token_to_idx.items():
                    if tok_str.startswith(prefix):
                        vec[2 + v_len + tok_idx] = 1.0

        return vec

    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        augment_partial: bool = False,
        random_seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Builds feature matrix X and target vector y for a given DataFrame.
        If augment_partial=True, generates multiple partial evidence representations
        per patient (initial chief complaint only, partial profile + denied symptoms,
        and full profile) to train the model natively on incomplete encounters.
        """
        import random
        rng = random.Random(random_seed)

        evidences_series = df["EVIDENCES"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else (x or [])
        ).tolist()
        ages = df["AGE"].tolist()
        sexes = df["SEX"].tolist()
        pathologies = df["PATHOLOGY"].tolist()
        initial_evs = (
            df["INITIAL_EVIDENCE"].tolist()
            if "INITIAL_EVIDENCE" in df.columns
            else [None] * len(df)
        )

        base_codes = list({t.split("_@_")[0] for t in self.vocab})

        X_rows: List[np.ndarray] = []
        y_labels: List[str] = []

        n_samples = len(df)
        for i in range(n_samples):
            evs = evidences_series[i]
            age = ages[i]
            sex = sexes[i]
            pathology = pathologies[i]
            init_ev = initial_evs[i] or (evs[0] if evs else None)

            ev_base_set = {str(e).split("_@_")[0] for e in evs}
            unassociated_codes = [c for c in base_codes if c not in ev_base_set]

            if not augment_partial:
                # Standard full profile
                X_rows.append(self.build_feature_vector(age=age, sex=sex, confirmed_symptoms=evs))
                y_labels.append(pathology)
            else:
                # Augmented Version 1: Chief complaint only (others unknown)
                conf_v1 = [init_ev] if init_ev else (evs[:1] if evs else [])
                X_rows.append(self.build_feature_vector(age=age, sex=sex, confirmed_symptoms=conf_v1, denied_symptoms=[]))
                y_labels.append(pathology)

                # Augmented Version 2: Partial profile (30-50% symptoms confirmed, 1-3 unassociated denied)
                if len(evs) > 1:
                    k_sub = max(1, len(evs) // 3)
                    sub_evs = list(set(conf_v1 + rng.sample(evs, k_sub)))
                    denied_v2 = rng.sample(unassociated_codes, min(3, len(unassociated_codes))) if unassociated_codes else []
                    X_rows.append(self.build_feature_vector(age=age, sex=sex, confirmed_symptoms=sub_evs, denied_symptoms=denied_v2))
                    y_labels.append(pathology)

                # Augmented Version 3: Mid-late profile (60-80% symptoms confirmed, 2-4 unassociated denied)
                if len(evs) > 2:
                    k_mid = max(2, (2 * len(evs)) // 3)
                    mid_evs = list(set(conf_v1 + rng.sample(evs, k_mid)))
                    denied_v3 = rng.sample(unassociated_codes, min(4, len(unassociated_codes))) if unassociated_codes else []
                    X_rows.append(self.build_feature_vector(age=age, sex=sex, confirmed_symptoms=mid_evs, denied_symptoms=denied_v3))
                    y_labels.append(pathology)

                # Augmented Version 4: Complete profile with confirmed + denied
                denied_v4 = rng.sample(unassociated_codes, min(3, len(unassociated_codes))) if unassociated_codes else []
                X_rows.append(self.build_feature_vector(age=age, sex=sex, confirmed_symptoms=evs, denied_symptoms=denied_v4))
                y_labels.append(pathology)

        X = np.array(X_rows, dtype=np.float32)
        y = self.label_encoder.transform(y_labels)
        return X, y

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        test_size: float = 0.0,
        random_state: int = 42,
        c_param: float = 1.0,
        max_iter: int = 100,
        tol: float = 1e-3,
        augment_partial: bool = True,
    ) -> Dict[str, Any]:
        """
        Fits the feature encoder and multi-class classifier on patient records.
        If augment_partial=True, augments training data with partial evidence variations.
        If val_df is provided, trains on all of train_df and evaluates on val_df.
        """
        # Parse evidences from train_df to establish vocabulary
        evidences_series = train_df["EVIDENCES"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else (x or [])
        )

        all_tokens = set()
        for ev_list in evidences_series:
            all_tokens.update(ev_list)

        self.vocab = sorted(list(all_tokens))
        self.token_to_idx = {token: i for i, token in enumerate(self.vocab)}
        self._build_code_to_vocab_indices()

        # Encode target pathologies
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(train_df["PATHOLOGY"])

        # Build training feature matrix (with partial evidence augmentation)
        X_train_full, y_train_full = self.build_feature_matrix(
            train_df, augment_partial=augment_partial, random_seed=random_state
        )

        # Handle validation split: explicit val_df vs internal split
        if val_df is not None:
            X_train, y_train = X_train_full, y_train_full
            X_val, y_val = self.build_feature_matrix(val_df, augment_partial=False)
        elif test_size > 0.0:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full, test_size=test_size, random_state=random_state, stratify=y_train_full
            )
        else:
            X_train, y_train = X_train_full, y_train_full
            X_val, y_val = X_train_full, y_train_full

        # Train multi-class Logistic Regression with softmax
        self.classifier = LogisticRegression(
            C=c_param,
            max_iter=max_iter,
            tol=tol,
            solver="lbfgs",
            random_state=random_state,
        )
        self.classifier.fit(X_train, y_train)
        self.is_trained = True

        # Compute validation evaluation metrics
        val_probs = self.classifier.predict_proba(X_val)
        val_preds = self.classifier.predict(X_val)

        n_classes = len(self.label_encoder.classes_)
        top3_k = min(3, n_classes)
        top5_k = min(5, n_classes)

        metrics = {
            "top1_accuracy": float(accuracy_score(y_val, val_preds)),
            "top3_accuracy": float(top_k_accuracy_score(y_val, val_probs, k=top3_k)) if n_classes > 3 else 1.0,
            "top5_accuracy": float(top_k_accuracy_score(y_val, val_probs, k=top5_k)) if n_classes > 5 else 1.0,
            "precision_macro": float(precision_score(y_val, val_preds, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_val, val_preds, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_val, val_preds, average="macro", zero_division=0)),
            "n_classes": n_classes,
            "vocab_size": len(self.vocab),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "augmented": augment_partial,
        }
        return metrics
        return metrics

    def evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive evaluation on test or validation dataset.
        Computes Top-1, Top-3, Top-5, Precision, Recall, F1, and Confusion Matrix.
        """
        if not self.is_trained or self.classifier is None or self.label_encoder is None:
            raise RuntimeError("DiagnosticEngine must be fitted or loaded before evaluation.")

        X, y_true = self.build_feature_matrix(df)
        probs = self.classifier.predict_proba(X)
        preds = self.classifier.predict(X)

        n_classes = len(self.label_encoder.classes_)
        top3_k = min(3, n_classes)
        top5_k = min(5, n_classes)

        top1 = float(accuracy_score(y_true, preds))
        top3 = float(top_k_accuracy_score(y_true, probs, k=top3_k)) if n_classes > 3 else 1.0
        top5 = float(top_k_accuracy_score(y_true, probs, k=top5_k)) if n_classes > 5 else 1.0

        prec_macro = float(precision_score(y_true, preds, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_true, preds, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_true, preds, average="macro", zero_division=0))

        prec_weighted = float(precision_score(y_true, preds, average="weighted", zero_division=0))
        rec_weighted = float(recall_score(y_true, preds, average="weighted", zero_division=0))
        f1_weighted = float(f1_score(y_true, preds, average="weighted", zero_division=0))

        conf_mat = confusion_matrix(y_true, preds)

        return {
            "top1_accuracy": top1,
            "top3_accuracy": top3,
            "top5_accuracy": top5,
            "precision_macro": prec_macro,
            "recall_macro": rec_macro,
            "f1_macro": f1_macro,
            "precision_weighted": prec_weighted,
            "recall_weighted": rec_weighted,
            "f1_weighted": f1_weighted,
            "confusion_matrix": conf_mat,
            "n_samples": len(df),
            "classes": list(self.label_encoder.classes_),
        }

    def predict_proba(
        self,
        evidences: Optional[Union[List[str], Set[str], str]] = None,
        age: Union[int, float] = 0,
        sex: str = "M",
        denied_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        confirmed_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        *args,
        **kwargs,
    ) -> Dict[str, float]:
        """
        Returns a dictionary mapping every pathology to its predicted probability.
        Supports both tri-state (confirmed, denied, unknown) and legacy calling.
        """
        if not self.is_trained or self.classifier is None or self.label_encoder is None:
            raise RuntimeError("DiagnosticEngine must be fitted or loaded before prediction.")

        # Determine confirmed symptoms from arguments
        if confirmed_symptoms is not None:
            conf = confirmed_symptoms
        elif evidences is not None and not (isinstance(evidences, (int, float)) and not isinstance(evidences, bool)):
            conf = evidences
        elif "confirmed" in kwargs:
            conf = kwargs["confirmed"]
        else:
            conf = []

        if isinstance(evidences, (int, float)) and not isinstance(evidences, bool):
            actual_age = evidences
            actual_sex = age if isinstance(age, str) else "M"
            conf = confirmed_symptoms if confirmed_symptoms is not None else []
            age = actual_age
            sex = actual_sex

        denied = denied_symptoms if denied_symptoms is not None else kwargs.get("denied", [])

        vec = self.build_feature_vector(
            age=age,
            sex=sex,
            confirmed_symptoms=conf,
            denied_symptoms=denied,
        ).reshape(1, -1)

        probs = self.fast_predict_proba_batch(vec)[0]

        return {
            str(cls_name): float(probs[i])
            for i, cls_name in enumerate(self.label_encoder.classes_)
        }

    def get_differential(
        self,
        evidences: Optional[Union[List[str], Set[str], str]] = None,
        age: Union[int, float] = 0,
        sex: str = "M",
        denied_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        top_k: int = 5,
        confirmed_symptoms: Optional[Union[List[str], Set[str], str]] = None,
        *args,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Returns the top-K candidate diseases ranked by probability, enriched with
        ICD-10 codes, clinical severity, and probability percentages.
        """
        proba_map = self.predict_proba(
            evidences=evidences,
            age=age,
            sex=sex,
            denied_symptoms=denied_symptoms,
            confirmed_symptoms=confirmed_symptoms,
        )
        sorted_candidates = sorted(proba_map.items(), key=lambda x: x[1], reverse=True)[:top_k]

        differential = []
        for condition_name, prob in sorted_candidates:
            cond_meta = self.decoder.decode_condition(condition_name)
            differential.append({
                "condition": condition_name,
                "probability": round(prob, 4),
                "probability_percent": round(prob * 100, 2),
                "icd10": cond_meta["icd10"],
                "severity": cond_meta["severity"],
            })

        return differential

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
        """
        Predicts differential diagnosis natively using tri-state features (confirmed and denied symptoms).
        Replaces the old 0.5 multiplier heuristic.
        """
        return self.get_differential(
            confirmed_symptoms=confirmed_symptoms,
            denied_symptoms=denied_symptoms,
            age=age,
            sex=sex,
            top_k=top_k,
        )

    def save(self, filepath: Union[str, Path]) -> None:
        """
        Saves the trained model, vocabulary, and label encoder to a joblib bundle.
        """
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained DiagnosticEngine.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "classifier": self.classifier,
            "label_encoder": self.label_encoder,
            "vocab": self.vocab,
            "token_to_idx": self.token_to_idx,
            "code_to_vocab_indices": self.code_to_vocab_indices,
        }
        joblib.dump(bundle, filepath)

    def load(self, filepath: Union[str, Path]) -> None:
        """
        Loads a pre-trained model bundle.
        """
        bundle = joblib.load(filepath)
        self.classifier = bundle["classifier"]
        self.label_encoder = bundle["label_encoder"]
        self.vocab = bundle["vocab"]
        self.token_to_idx = bundle["token_to_idx"]
        self.code_to_vocab_indices = bundle.get("code_to_vocab_indices") or {}
        if not self.code_to_vocab_indices:
            self._build_code_to_vocab_indices()
        if hasattr(self.classifier, "coef_") and self.classifier.coef_ is not None:
            self.weights = self.classifier.coef_.T.astype(np.float32)
            self.bias = self.classifier.intercept_.astype(np.float32)
        self.is_trained = True

    def fast_predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        """Fast BLAS-accelerated softmax inference for batch of feature vectors."""
        if self.weights is not None and self.bias is not None:
            scores = X @ self.weights + self.bias
            scores -= np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return self.classifier.predict_proba(X)
