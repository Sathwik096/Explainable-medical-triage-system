"""
Structured Schemas & Clinical Severity-to-Triage Mapping
=========================================================
Canonical Pydantic v2 schemas for the multi-agent diagnostic pipeline:
- PatientRecord: demographics, confirmed/denied evidence, and decoded clinical text
- ConsultationResult: GP + specialist agent opinions and fused differential
- ReferralDecision: urgency tier + care destination (Self-Care, GP, Specialist, ER)
- ExplanationReport: plain-language report grounded in observed audit evidence
- PipelineState: shared orchestrator state and full clinician audit log
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class UrgencyLevel(str, Enum):
    EMERGENCY = "Emergency"
    URGENT = "Urgent"
    MODERATE = "Moderate"
    ROUTINE = "Routine"
    SELF_CARE = "Self-Care"


class CareDestination(str, Enum):
    ER = "ER"
    SPECIALIST = "Specialist"
    GP = "GP"
    SELF_CARE = "Self-Care"


SEVERITY_TO_TRIAGE: Dict[int, Dict[str, Any]] = {
    1: {
        "urgency": UrgencyLevel.EMERGENCY,
        "destination": CareDestination.ER,
        "description": "Immediate emergency care / life-support evaluation",
    },
    2: {
        "urgency": UrgencyLevel.URGENT,
        "destination": CareDestination.ER,
        "description": "Urgent Emergency Department evaluation",
    },
    3: {
        "urgency": UrgencyLevel.MODERATE,
        "destination": CareDestination.SPECIALIST,
        "description": "Same-day specialist clinic or urgent outpatient evaluation",
    },
    4: {
        "urgency": UrgencyLevel.ROUTINE,
        "destination": CareDestination.GP,
        "description": "Scheduled General Practitioner (primary care) consultation",
    },
    5: {
        "urgency": UrgencyLevel.SELF_CARE,
        "destination": CareDestination.SELF_CARE,
        "description": "Home self-care management with symptom monitoring",
    },
}


def map_severity_to_triage(severity: int) -> Dict[str, Any]:
    """Maps a DDXPlus severity tier (1=most critical .. 5=mildest) to urgency and care destination."""
    clamped = max(1, min(5, int(severity)))
    return dict(SEVERITY_TO_TRIAGE[clamped])


class DecodedEvidenceItem(BaseModel):
    token: str
    code: str
    question_en: str
    is_antecedent: bool = False
    data_type: str = "B"
    value_code: Optional[str] = None
    value_meaning: Any = None
    clinical_text: str


class PatientRecord(BaseModel):
    patient_id: str = "PATIENT-001"
    age: int = Field(..., ge=0, le=120)
    sex: Literal["M", "F"] = "M"
    initial_evidence: str = ""
    confirmed_tokens: List[str] = Field(default_factory=list)
    denied_codes: List[str] = Field(default_factory=list)
    asked_codes: List[str] = Field(default_factory=list)
    confirmed_positives: List[DecodedEvidenceItem] = Field(default_factory=list)
    confirmed_negatives: List[DecodedEvidenceItem] = Field(default_factory=list)


class IntakeTurnRecord(BaseModel):
    turn: int
    question_code: str
    question_text: str
    answer_text: str
    selected_tokens: List[str] = Field(default_factory=list)
    is_present: bool
    expected_info_gain: float = 0.0
    top_condition_after: str = ""
    confidence_after: float = 0.0


class DifferentialCandidate(BaseModel):
    condition: str
    probability: float = Field(..., ge=0.0, le=1.0)
    icd10: str = "Unknown"
    severity: int = Field(default=4, ge=1, le=5)
    rationale: str = ""

    @property
    def probability_percent(self) -> float:
        return round(self.probability * 100.0, 2)


class LLMDifferentialPick(BaseModel):
    condition: str = Field(..., description="Exact pathology name from candidate list")
    probability: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., description="Brief clinical reasoning tied to observed symptoms")


class SpecialistLLMSchema(BaseModel):
    """Structured output schema requested from each LLM consultation role."""
    top_diagnoses: List[LLMDifferentialPick] = Field(..., min_length=1, max_length=5)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_evidence_cited: List[str] = Field(default_factory=list)
    missing_evidence_to_query: List[str] = Field(default_factory=list)
    reasoning: str = ""

    @field_validator("top_diagnoses")
    @classmethod
    def _ensure_non_empty(cls, v: List[LLMDifferentialPick]) -> List[LLMDifferentialPick]:
        if not v:
            raise ValueError("top_diagnoses must contain at least one candidate.")
        return v


class SpecialistOpinion(BaseModel):
    role: str
    top_diagnoses: List[DifferentialCandidate] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_evidence_cited: List[str] = Field(default_factory=list)
    missing_evidence_to_query: List[str] = Field(default_factory=list)
    reasoning: str = ""
    source: Literal["openai", "ml_fallback"] = "ml_fallback"


class ConsultationResult(BaseModel):
    opinions: List[SpecialistOpinion] = Field(default_factory=list)
    fused_differential: List[DifferentialCandidate] = Field(default_factory=list)
    top_diagnosis: str = "Unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fusion_method: str = "weighted_gp_specialist_ml"
    recommended_focus_symptoms: List[str] = Field(default_factory=list)
    needs_more_intake: bool = True


class ReferralLLMSchema(BaseModel):
    """Structured output schema requested from the Referral Agent LLM."""
    urgency: UrgencyLevel
    destination: CareDestination
    red_flags_detected: List[str] = Field(default_factory=list)
    rationale: str
    escalation_advice: str


class ReferralDecision(BaseModel):
    urgency: UrgencyLevel
    destination: CareDestination
    severity_tier: int = Field(..., ge=1, le=5)
    red_flags_detected: List[str] = Field(default_factory=list)
    rationale: str
    escalation_advice: str
    safety_guardrail_applied: bool = False
    source: Literal["openai", "deterministic_guardrail"] = "deterministic_guardrail"


class ExplainerLLMSchema(BaseModel):
    """Structured output schema requested from the Explainer Agent LLM."""
    summary: str
    why_this_diagnosis: str
    evidence_used: List[str] = Field(default_factory=list)
    ruled_out_conditions: List[str] = Field(default_factory=list)
    urgency_and_next_steps: str
    grounded_evidence_codes: List[str] = Field(default_factory=list)


class ExplanationReport(BaseModel):
    summary: str
    why_this_diagnosis: str
    evidence_used: List[str] = Field(default_factory=list)
    ruled_out_conditions: List[str] = Field(default_factory=list)
    urgency_and_next_steps: str
    limitations_disclaimer: str = (
        "Research decision-support prototype based on DDXPlus synthetic patterns; "
        "not a substitute for assessment by a qualified clinician."
    )
    grounded_evidence_codes: List[str] = Field(default_factory=list)
    faithfulness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Literal["openai", "template_fallback"] = "template_fallback"


class AuditEvent(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    step: Literal["init", "intake", "consultation", "referral", "explainer", "error"]
    actor: str
    summary: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class PipelineState(BaseModel):
    patient: PatientRecord
    turn: int = 0
    max_turns: int = 10
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    intake_turns: List[IntakeTurnRecord] = Field(default_factory=list)
    consultation: Optional[ConsultationResult] = None
    referral: Optional[ReferralDecision] = None
    explanation: Optional[ExplanationReport] = None
    completed: bool = False
    stopped_reason: str = ""
    audit_log: List[AuditEvent] = Field(default_factory=list)

    def log_event(
        self,
        step: Literal["init", "intake", "consultation", "referral", "explainer", "error"],
        actor: str,
        summary: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.audit_log.append(
            AuditEvent(
                step=step,
                actor=actor,
                summary=summary,
                payload=payload or {},
            )
        )

