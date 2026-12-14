"""
Referral Agent (Urgency Assessment & Care Destination Routing)
==============================================================
Determines triage urgency and clinical care destination (Self-Care, GP,
Specialist, ER) from the fused consultation differential and patient evidence,
enforcing a deterministic safety guardrail against critical under-triage.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from src.decoder import DDXPlusDecoder
from src.llm_client import LLMUnavailableError, OpenAIStructuredClient
from src.schemas import (
    CareDestination,
    ConsultationResult,
    PatientRecord,
    ReferralDecision,
    ReferralLLMSchema,
    UrgencyLevel,
    map_severity_to_triage,
)


DESTINATION_RANK = {
    CareDestination.SELF_CARE: 1,
    CareDestination.GP: 2,
    CareDestination.SPECIALIST: 3,
    CareDestination.ER: 4,
}

URGENCY_RANK = {
    UrgencyLevel.SELF_CARE: 1,
    UrgencyLevel.ROUTINE: 2,
    UrgencyLevel.MODERATE: 3,
    UrgencyLevel.URGENT: 4,
    UrgencyLevel.EMERGENCY: 5,
}


class ReferralAgent:
    """
    Assigns urgency tier and care destination with an explicit critical-severity guardrail.
    """

    def __init__(
        self,
        decoder: Optional[DDXPlusDecoder] = None,
        llm_client: Optional[OpenAIStructuredClient] = None,
        use_llm: bool = True,
        critical_prob_floor: float = 0.15,
    ):
        self.decoder = decoder or DDXPlusDecoder()
        self.llm_client = llm_client or OpenAIStructuredClient()
        self.use_llm = use_llm
        self.critical_prob_floor = critical_prob_floor

    def _compute_safety_floor(
        self,
        consultation: ConsultationResult,
    ) -> Tuple[int, List[str]]:
        """
        Finds the most urgent severity tier warranted by the top diagnosis or
        any high-severity (1-2) differential candidate above `critical_prob_floor`.
        """
        diff = consultation.fused_differential
        if not diff:
            return 4, []

        effective_severity = int(diff[0].severity)
        red_flags: List[str] = []

        for cand in diff[:5]:
            if cand.severity in (1, 2) and (
                cand.condition == consultation.top_diagnosis
                or cand.probability >= self.critical_prob_floor
            ):
                effective_severity = min(effective_severity, int(cand.severity))
                red_flags.append(
                    f"{cand.condition} (Severity {cand.severity}/5, {cand.probability_percent}%)"
                )

        return effective_severity, red_flags

    def _build_prompt(
        self,
        patient: PatientRecord,
        consultation: ConsultationResult,
        floor_severity: int,
        red_flags: List[str],
    ) -> Tuple[str, str]:
        system_prompt = (
            "You are a clinical triage and care-referral nurse/physician. "
            "Based on the fused differential diagnosis and documented evidence, select an "
            "urgency level (Emergency, Urgent, Moderate, Routine, Self-Care) and a care "
            "destination (ER, Specialist, GP, Self-Care). Never under-triage life-threatening "
            "Severity 1 or 2 possibilities."
        )
        diff_lines = [
            f"- {c.condition}: {c.probability_percent}% (Severity {c.severity}/5, ICD-10 {c.icd10})"
            for c in consultation.fused_differential[:5]
        ]
        pos_lines = [f"- {p.clinical_text}" for p in patient.confirmed_positives]
        user_prompt = (
            f"Patient: Age {patient.age}, Sex {patient.sex}\n"
            f"Fused Differential:\n{chr(10).join(diff_lines)}\n\n"
            f"Confirmed Evidence:\n{chr(10).join(pos_lines) if pos_lines else '- None'}\n\n"
            f"Detected Critical-Severity Signals (Floor Severity {floor_severity}/5): "
            f"{red_flags if red_flags else 'None'}\n\n"
            "Return the structured urgency, destination, red flags, clinical rationale, and escalation advice."
        )
        return system_prompt, user_prompt

    def refer(
        self,
        patient: PatientRecord,
        consultation: ConsultationResult,
    ) -> ReferralDecision:
        """Produces a validated ReferralDecision with critical under-triage protection."""
        floor_severity, red_flags = self._compute_safety_floor(consultation)
        floor_triage = map_severity_to_triage(floor_severity)
        floor_urgency: UrgencyLevel = floor_triage["urgency"]
        floor_dest: CareDestination = floor_triage["destination"]

        if self.use_llm and self.llm_client.is_configured:
            try:
                sys_p, usr_p = self._build_prompt(patient, consultation, floor_severity, red_flags)
                parsed = self.llm_client.parse_structured(sys_p, usr_p, ReferralLLMSchema)

                final_urgency = parsed.urgency
                final_dest = parsed.destination
                guardrail_applied = False

                if URGENCY_RANK[final_urgency] < URGENCY_RANK[floor_urgency]:
                    final_urgency = floor_urgency
                    guardrail_applied = True
                if DESTINATION_RANK[final_dest] < DESTINATION_RANK[floor_dest]:
                    final_dest = floor_dest
                    guardrail_applied = True

                merged_flags = list(dict.fromkeys(red_flags + parsed.red_flags_detected))
                rationale = parsed.rationale
                if guardrail_applied:
                    rationale += (
                        f" [Safety guardrail enforced minimum {floor_urgency.value} / "
                        f"{floor_dest.value} based on Severity {floor_severity}/5 risk.]"
                    )

                return ReferralDecision(
                    urgency=final_urgency,
                    destination=final_dest,
                    severity_tier=floor_severity,
                    red_flags_detected=merged_flags,
                    rationale=rationale,
                    escalation_advice=parsed.escalation_advice,
                    safety_guardrail_applied=guardrail_applied,
                    source="openai",
                )
            except LLMUnavailableError:
                pass

        escalation = (
            "Seek immediate emergency medical attention if symptoms worsen, breathing becomes "
            "labored, chest pain escalates, or consciousness changes."
            if floor_severity <= 3
            else "Contact a primary care clinician if symptoms persist beyond 48-72 hours or worsen."
        )
        rationale = (
            f"Primary suspected condition is {consultation.top_diagnosis} "
            f"({round(consultation.confidence * 100, 1)}% confidence); "
            f"{floor_triage['description']}."
        )
        return ReferralDecision(
            urgency=floor_urgency,
            destination=floor_dest,
            severity_tier=floor_severity,
            red_flags_detected=red_flags,
            rationale=rationale,
            escalation_advice=escalation,
            safety_guardrail_applied=bool(red_flags),
            source="deterministic_guardrail",
        )

