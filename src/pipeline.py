"""
Multi-Agent Diagnostic Pipeline Orchestrator
============================================
Explicit Python control flow implementing the Review-2 architecture:
  Patient Input -> Intake Agent <-> Consultation Agents (confidence < tau loop)
                -> Referral Agent -> Explainer Agent

Maintains a shared Pydantic `PipelineState` and chronological `audit_log`
recording every question, answer, specialist opinion, and decision.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.consultation_agents import ConsultationAgents
from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.explainer_agent import ExplainerAgent
from src.intake_agent import IntakeAgent, PatientSimulator
from src.llm_client import OpenAIStructuredClient
from src.referral_agent import ReferralAgent
from src.schemas import (
    DecodedEvidenceItem,
    IntakeTurnRecord,
    PatientRecord,
    PipelineState,
)


class DiagnosticPipeline:
    """
    Coordinates Intake, Consultation, Referral, and Explainer agents over
    a shared `PipelineState`.
    """

    def __init__(
        self,
        decoder: Optional[DDXPlusDecoder] = None,
        engine: Optional[DiagnosticEngine] = None,
        intake_agent: Optional[IntakeAgent] = None,
        consultation_agents: Optional[ConsultationAgents] = None,
        referral_agent: Optional[ReferralAgent] = None,
        explainer_agent: Optional[ExplainerAgent] = None,
        llm_client: Optional[OpenAIStructuredClient] = None,
        use_llm: bool = True,
        model_path: str = "models/diagnostic_model.joblib",
        openai_model: str = "gpt-4o-mini",
    ):
        self.decoder = decoder or DDXPlusDecoder()
        self.engine = engine or DiagnosticEngine(decoder=self.decoder, model_path=model_path)
        self.llm_client = llm_client or OpenAIStructuredClient(model=openai_model)
        self.use_llm = use_llm

        self.intake_agent = intake_agent or IntakeAgent(
            engine=self.engine,
            decoder=self.decoder,
            use_red_flag_boost=True,
            question_policy="information_gain",
            use_prerequisite_gating=True,
        )
        self.consultation_agents = consultation_agents or ConsultationAgents(
            engine=self.engine,
            decoder=self.decoder,
            llm_client=self.llm_client,
            use_llm=use_llm,
        )
        self.referral_agent = referral_agent or ReferralAgent(
            decoder=self.decoder,
            llm_client=self.llm_client,
            use_llm=use_llm,
        )
        self.explainer_agent = explainer_agent or ExplainerAgent(
            llm_client=self.llm_client,
            use_llm=use_llm,
        )

    @property
    def llm_active(self) -> bool:
        return bool(self.use_llm and self.llm_client.is_configured)

    def _decode_item(self, token: str) -> DecodedEvidenceItem:
        return DecodedEvidenceItem(**self.decoder.decode_token(token))

    def init_state(
        self,
        age: int,
        sex: str,
        initial_evidence: str,
        patient_id: str = "PATIENT-001",
        confidence_threshold: float = 0.80,
        max_turns: int = 10,
        run_initial_consult: bool = True,
    ) -> PipelineState:
        """Initializes shared pipeline state from initial patient input."""
        clean_sex = "F" if str(sex).upper() == "F" else "M"
        confirmed = [initial_evidence] if initial_evidence else []
        asked = [initial_evidence.split("_@_")[0]] if initial_evidence else []
        positives = [self._decode_item(initial_evidence)] if initial_evidence else []

        patient = PatientRecord(
            patient_id=patient_id,
            age=int(age),
            sex=clean_sex,
            initial_evidence=initial_evidence,
            confirmed_tokens=confirmed,
            denied_codes=[],
            asked_codes=asked,
            confirmed_positives=positives,
            confirmed_negatives=[],
        )
        state = PipelineState(
            patient=patient,
            turn=0,
            max_turns=max_turns,
            confidence_threshold=confidence_threshold,
        )
        state.log_event(
            step="init",
            actor="PatientInput",
            summary=f"Initialized consultation for age {age}, sex {clean_sex}, complaint {initial_evidence}.",
            payload={"initial_evidence": initial_evidence, "patient_id": patient_id},
        )
        if run_initial_consult:
            self.run_consultation(state)
        return state

    def run_consultation(self, state: PipelineState) -> PipelineState:
        """Runs GP + Specialist consultation and records opinions into shared state."""
        result = self.consultation_agents.consult(
            patient=state.patient,
            confidence_threshold=state.confidence_threshold,
        )
        state.consultation = result
        state.log_event(
            step="consultation",
            actor="ConsultationAgents",
            summary=(
                f"Fused top diagnosis: {result.top_diagnosis} "
                f"({round(result.confidence * 100, 1)}%, {result.fusion_method})."
            ),
            payload={
                "top_diagnosis": result.top_diagnosis,
                "confidence": result.confidence,
                "needs_more_intake": result.needs_more_intake,
                "roles": [op.role for op in result.opinions],
                "sources": [op.source for op in result.opinions],
            },
        )
        return state

    def next_intake_question(
        self,
        state: PipelineState,
        policy: Optional[str] = None,
        use_prerequisite_gating: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Selects the next best follow-up question given current shared state."""
        return self.intake_agent.select_next_question(
            confirmed_tokens=state.patient.confirmed_tokens,
            neg_codes=set(state.patient.denied_codes),
            age=state.patient.age,
            sex=state.patient.sex,
            asked_codes=set(state.patient.asked_codes),
            policy=policy,
            use_prerequisite_gating=use_prerequisite_gating,
        )

    def apply_answer(
        self,
        state: PipelineState,
        question: Dict[str, Any],
        selected_tokens: List[str],
        answer_text: str,
        run_consult: bool = True,
    ) -> PipelineState:
        """
        Records a patient's answer to a follow-up question, triggers Consultation,
        and checks stopping criteria (`confidence >= tau` or `turn >= max_turns`).
        """
        q_code = question["code"]
        if q_code not in state.patient.asked_codes:
            state.patient.asked_codes.append(q_code)

        is_present = len(selected_tokens) > 0
        if is_present:
            for tok in selected_tokens:
                if tok not in state.patient.confirmed_tokens:
                    state.patient.confirmed_tokens.append(tok)
                    state.patient.confirmed_positives.append(self._decode_item(tok))
        else:
            if q_code not in state.patient.denied_codes:
                state.patient.denied_codes.append(q_code)
                state.patient.confirmed_negatives.append(self._decode_item(q_code))

        state.turn += 1
        if run_consult:
            self.run_consultation(state)

        top_diag = state.consultation.top_diagnosis if state.consultation else "Unknown"
        top_conf = state.consultation.confidence if state.consultation else 0.0

        state.intake_turns.append(
            IntakeTurnRecord(
                turn=state.turn,
                question_code=q_code,
                question_text=question["question_en"],
                answer_text=answer_text,
                selected_tokens=list(selected_tokens),
                is_present=is_present,
                expected_info_gain=float(question.get("expected_info_gain", 0.0)),
                top_condition_after=top_diag,
                confidence_after=top_conf,
            )
        )
        state.log_event(
            step="intake",
            actor="IntakeAgent",
            summary=f"Turn {state.turn} [{q_code}] -> {answer_text} (Top: {top_diag} {round(top_conf * 100, 1)}%).",
            payload={
                "turn": state.turn,
                "question_code": q_code,
                "selected_tokens": selected_tokens,
                "is_present": is_present,
            },
        )

        if state.consultation and state.consultation.confidence >= state.confidence_threshold:
            state.stopped_reason = "confidence_threshold_reached"
            self.finalize(state)
        elif state.turn >= state.max_turns:
            state.stopped_reason = "max_turns_reached"
            self.finalize(state)

        return state

    def finalize(self, state: PipelineState) -> PipelineState:
        """Runs Referral + Explainer agents and seals the pipeline state."""
        if state.consultation is None:
            self.run_consultation(state)

        assert state.consultation is not None
        referral = self.referral_agent.refer(state.patient, state.consultation)
        state.referral = referral
        state.log_event(
            step="referral",
            actor="ReferralAgent",
            summary=f"Urgency={referral.urgency.value}, Destination={referral.destination.value}.",
            payload={
                "urgency": referral.urgency.value,
                "destination": referral.destination.value,
                "severity_tier": referral.severity_tier,
                "safety_guardrail_applied": referral.safety_guardrail_applied,
                "source": referral.source,
            },
        )

        explanation = self.explainer_agent.explain(state.patient, state.consultation, referral)
        state.explanation = explanation
        state.log_event(
            step="explainer",
            actor="ExplainerAgent",
            summary=f"Generated plain-language report (faithfulness={explanation.faithfulness_score}).",
            payload={
                "faithfulness_score": explanation.faithfulness_score,
                "grounded_count": len(explanation.grounded_evidence_codes),
                "source": explanation.source,
            },
        )

        if not state.stopped_reason:
            state.stopped_reason = "completed"
        state.completed = True
        return state

    def run_patient(
        self,
        patient_sim: PatientSimulator,
        confidence_threshold: float = 0.80,
        max_turns: int = 10,
        patient_id: str = "SIM-001",
    ) -> PipelineState:
        """Executes the full automated multi-agent triage loop for a simulated patient."""
        state = self.init_state(
            age=patient_sim.age,
            sex=patient_sim.sex,
            initial_evidence=patient_sim.initial_evidence,
            patient_id=patient_id,
            confidence_threshold=confidence_threshold,
            max_turns=max_turns,
            run_initial_consult=True,
        )

        if state.consultation and state.consultation.confidence >= confidence_threshold:
            state.stopped_reason = "confidence_threshold_reached"
            return self.finalize(state)

        while not state.completed and state.turn < max_turns:
            next_q = self.next_intake_question(state)
            if next_q is None:
                state.stopped_reason = "no_further_questions"
                return self.finalize(state)

            ans = patient_sim.answer_question(next_q["code"])
            tokens = [ans["confirmed_token"]] if ans["is_present"] and ans["confirmed_token"] else []
            self.apply_answer(
                state=state,
                question=next_q,
                selected_tokens=tokens,
                answer_text=ans["answer_text"],
                run_consult=True,
            )

        if not state.completed:
            self.finalize(state)
        return state

    @staticmethod
    def load_api_key_present() -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

