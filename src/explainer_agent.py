"""
Explainer Agent (Audit-Grounded Plain-Language Reporting)
=========================================================
Synthesizes a non-expert-friendly explanation strictly grounded in the
confirmed/denied evidence and audit trail produced during the session, and
scores grounding faithfulness against observed evidence codes.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

from src.llm_client import LLMUnavailableError, OpenAIStructuredClient
from src.schemas import (
    ConsultationResult,
    ExplanationReport,
    ExplainerLLMSchema,
    PatientRecord,
    ReferralDecision,
)


class ExplainerAgent:
    """
    Generates plain-language, auditable patient and clinician explanations.
    """

    def __init__(
        self,
        llm_client: Optional[OpenAIStructuredClient] = None,
        use_llm: bool = True,
    ):
        self.llm_client = llm_client or OpenAIStructuredClient()
        self.use_llm = use_llm

    @staticmethod
    def compute_faithfulness(
        cited_codes: List[str],
        observed_codes: Set[str],
    ) -> float:
        """
        Computes fraction of cited evidence codes that were actually observed in the session.
        """
        if not cited_codes:
            return 1.0 if observed_codes else 0.0
        valid = sum(1 for c in cited_codes if c.split("_@_")[0] in observed_codes)
        return round(valid / len(cited_codes), 4)

    def _build_prompt(
        self,
        patient: PatientRecord,
        consultation: ConsultationResult,
        referral: ReferralDecision,
    ) -> Tuple[str, str]:
        system_prompt = (
            "You are a clinical communication specialist writing a plain-language summary for "
            "a patient and reviewing clinician. Cite ONLY the confirmed and denied evidence "
            "listed below—do not invent symptoms, test results, or medical history."
        )
        pos_lines = [f"- {p.code}: {p.clinical_text}" for p in patient.confirmed_positives]
        neg_lines = [f"- {n.code}: {n.question_en} (Denied)" for n in patient.confirmed_negatives]
        diff_lines = [
            f"- {c.condition} ({c.probability_percent}%, ICD-10 {c.icd10})"
            for c in consultation.fused_differential[:4]
        ]

        user_prompt = (
            f"Patient: Age {patient.age}, Sex {patient.sex}\n"
            f"Top Diagnosis: {consultation.top_diagnosis} ({round(consultation.confidence * 100, 1)}%)\n"
            f"Differential:\n{chr(10).join(diff_lines)}\n\n"
            f"Urgency & Destination: {referral.urgency.value} -> {referral.destination.value}\n"
            f"Referral Rationale: {referral.rationale}\n\n"
            f"Confirmed Evidence:\n{chr(10).join(pos_lines) if pos_lines else '- None'}\n\n"
            f"Denied Evidence:\n{chr(10).join(neg_lines) if neg_lines else '- None'}\n\n"
            "Produce a clear plain-language explanation and list the exact observed evidence "
            "codes (e.g., E_91) in grounded_evidence_codes."
        )
        return system_prompt, user_prompt

    def explain(
        self,
        patient: PatientRecord,
        consultation: ConsultationResult,
        referral: ReferralDecision,
    ) -> ExplanationReport:
        """Generates a plain-language, evidence-grounded ExplanationReport."""
        observed_codes: Set[str] = {
            t.split("_@_")[0] for t in patient.confirmed_tokens
        } | set(patient.denied_codes)

        if self.use_llm and self.llm_client.is_configured:
            try:
                sys_p, usr_p = self._build_prompt(patient, consultation, referral)
                parsed = self.llm_client.parse_structured(sys_p, usr_p, ExplainerLLMSchema)
                grounded = [
                    c for c in parsed.grounded_evidence_codes if c.split("_@_")[0] in observed_codes
                ]
                faithfulness = self.compute_faithfulness(
                    parsed.grounded_evidence_codes, observed_codes
                )
                return ExplanationReport(
                    summary=parsed.summary,
                    why_this_diagnosis=parsed.why_this_diagnosis,
                    evidence_used=parsed.evidence_used,
                    ruled_out_conditions=parsed.ruled_out_conditions,
                    urgency_and_next_steps=parsed.urgency_and_next_steps,
                    grounded_evidence_codes=grounded or sorted(observed_codes),
                    faithfulness_score=faithfulness,
                    source="openai",
                )
            except LLMUnavailableError:
                pass

        pos_texts = [p.clinical_text for p in patient.confirmed_positives]
        neg_texts = [f"No: {n.question_en}" for n in patient.confirmed_negatives]
        alternatives = [
            f"{c.condition} ({c.probability_percent}%)"
            for c in consultation.fused_differential[1:4]
        ]

        summary = (
            f"Based on {len(patient.confirmed_positives)} confirmed finding(s) and "
            f"{len(patient.confirmed_negatives)} ruled-out symptom(s), the leading assessment "
            f"is {consultation.top_diagnosis} ({round(consultation.confidence * 100, 1)}% confidence). "
            f"Recommended care: {referral.urgency.value} evaluation at {referral.destination.value}."
        )
        why = (
            f"{consultation.top_diagnosis} best matches the patient's reported profile "
            f"(age {patient.age}, sex {patient.sex}) and confirmed symptoms"
            + (f": {', '.join(pos_texts[:4])}." if pos_texts else ".")
        )
        if alternatives:
            why += f" Other possibilities still considered include {', '.join(alternatives)}."

        return ExplanationReport(
            summary=summary,
            why_this_diagnosis=why,
            evidence_used=pos_texts + neg_texts,
            ruled_out_conditions=alternatives,
            urgency_and_next_steps=f"{referral.rationale} {referral.escalation_advice}",
            grounded_evidence_codes=sorted(observed_codes),
            faithfulness_score=1.0,
            source="template_fallback",
        )

