"""
Unit & Integration Tests for the Review-2 Multi-Agent Pipeline
================================================================
Tests schemas, severity-to-triage mapping, OpenAI structured client retries,
Consultation fusion, Referral safety guardrails, Explainer grounding, and the
end-to-end DiagnosticPipeline orchestrator.
"""

import unittest
from types import SimpleNamespace
import pandas as pd

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import PatientSimulator
from src.llm_client import LLMUnavailableError, OpenAIStructuredClient
from src.pipeline import DiagnosticPipeline
from src.referral_agent import ReferralAgent
from src.explainer_agent import ExplainerAgent
from src.schemas import (
    CareDestination,
    ConsultationResult,
    DifferentialCandidate,
    ExplainerLLMSchema,
    LLMDifferentialPick,
    PatientRecord,
    ReferralLLMSchema,
    SpecialistLLMSchema,
    UrgencyLevel,
    map_severity_to_triage,
)


class _StubCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def parse(self, **kwargs):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        msg = SimpleNamespace(parsed=item, content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _StubOpenAIClient:
    def __init__(self, responses):
        self.completions = _StubCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class TestMultiAgentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = DDXPlusDecoder(
            evidences_path="data/raw/release_evidences.json",
            conditions_path="data/raw/release_conditions.json",
        )
        cls.engine = DiagnosticEngine(
            decoder=cls.decoder,
            model_path="models/diagnostic_model.joblib",
        )
        df = pd.read_csv("data/processed/ddxplus_train_10k.csv")
        cls.sample_patient = df.iloc[0]

    def test_severity_to_triage_mapping(self):
        self.assertEqual(map_severity_to_triage(1)["destination"], CareDestination.ER)
        self.assertEqual(map_severity_to_triage(2)["destination"], CareDestination.ER)
        self.assertEqual(map_severity_to_triage(3)["destination"], CareDestination.SPECIALIST)
        self.assertEqual(map_severity_to_triage(4)["destination"], CareDestination.GP)
        self.assertEqual(map_severity_to_triage(5)["destination"], CareDestination.SELF_CARE)

    def test_llm_client_unconfigured_and_retry(self):
        unconf = OpenAIStructuredClient(api_key="")
        self.assertFalse(unconf.is_configured)
        with self.assertRaises(LLMUnavailableError):
            unconf.parse_structured("sys", "usr", ReferralLLMSchema)

        valid_ref = ReferralLLMSchema(
            urgency=UrgencyLevel.ROUTINE,
            destination=CareDestination.GP,
            red_flags_detected=[],
            rationale="Stable routine presentation.",
            escalation_advice="Return if worse.",
        )
        stub = _StubOpenAIClient([RuntimeError("transient"), valid_ref])
        client = OpenAIStructuredClient(client=stub, max_retries=2)
        out = client.parse_structured("sys", "usr", ReferralLLMSchema)
        self.assertEqual(out.destination, CareDestination.GP)
        self.assertEqual(stub.completions.calls, 2)

    def test_referral_critical_safety_guardrail(self):
        under_triage_llm = ReferralLLMSchema(
            urgency=UrgencyLevel.SELF_CARE,
            destination=CareDestination.SELF_CARE,
            red_flags_detected=[],
            rationale="Looks mild.",
            escalation_advice="Rest at home.",
        )
        stub = _StubOpenAIClient([under_triage_llm])
        llm_client = OpenAIStructuredClient(client=stub)
        agent = ReferralAgent(decoder=self.decoder, llm_client=llm_client, use_llm=True)

        patient = PatientRecord(age=58, sex="M", initial_evidence="E_53", confirmed_tokens=["E_53"])
        consult = ConsultationResult(
            top_diagnosis="Anaphylaxis",
            confidence=0.72,
            fused_differential=[
                DifferentialCandidate(
                    condition="Anaphylaxis",
                    probability=0.72,
                    icd10="T78.2",
                    severity=1,
                )
            ],
        )
        decision = agent.refer(patient, consult)
        self.assertTrue(decision.safety_guardrail_applied)
        self.assertEqual(decision.urgency, UrgencyLevel.EMERGENCY)
        self.assertEqual(decision.destination, CareDestination.ER)

    def test_explainer_faithfulness_scoring(self):
        observed = {"E_201", "E_91"}
        self.assertEqual(ExplainerAgent.compute_faithfulness(["E_201", "E_91"], observed), 1.0)
        self.assertEqual(ExplainerAgent.compute_faithfulness(["E_201", "E_999"], observed), 0.5)

        llm_exp = ExplainerLLMSchema(
            summary="Likely URTI.",
            why_this_diagnosis="Cough and fever match.",
            evidence_used=["Cough", "Fever"],
            ruled_out_conditions=["Pneumonia"],
            urgency_and_next_steps="Rest and monitor.",
            grounded_evidence_codes=["E_201", "E_999"],
        )
        stub = _StubOpenAIClient([llm_exp])
        explainer = ExplainerAgent(llm_client=OpenAIStructuredClient(client=stub), use_llm=True)
        patient = PatientRecord(
            age=30,
            sex="F",
            initial_evidence="E_201",
            confirmed_tokens=["E_201"],
            denied_codes=["E_91"],
        )
        consult = ConsultationResult(top_diagnosis="URTI", confidence=0.88)
        referral = ReferralAgent(decoder=self.decoder, use_llm=False).refer(patient, consult)
        report = explainer.explain(patient, consult, referral)
        self.assertEqual(report.faithfulness_score, 0.5)
        self.assertEqual(report.grounded_evidence_codes, ["E_201"])

    def test_end_to_end_pipeline_offline_and_mocked_llm(self):
        # 1. Offline fallback mode
        pipeline_offline = DiagnosticPipeline(
            decoder=self.decoder,
            engine=self.engine,
            use_llm=False,
        )
        sim = PatientSimulator(self.sample_patient, decoder=self.decoder)
        state = pipeline_offline.run_patient(sim, confidence_threshold=0.80, max_turns=5)

        self.assertTrue(state.completed)
        self.assertIsNotNone(state.consultation)
        self.assertIsNotNone(state.referral)
        self.assertIsNotNone(state.explanation)
        self.assertGreater(len(state.audit_log), 0)
        self.assertIn("consultation", [e.step for e in state.audit_log])
        self.assertIn("referral", [e.step for e in state.audit_log])
        self.assertIn("explainer", [e.step for e in state.audit_log])
        self.assertTrue(state.model_dump_json())

        # 2. Mocked OpenAI end-to-end single-step + finalize
        gp_resp = SpecialistLLMSchema(
            top_diagnoses=[
                LLMDifferentialPick(condition="Allergic sinusitis", probability=0.85, rationale="Matches itchy nose."),
                LLMDifferentialPick(condition="URTI", probability=0.15, rationale="Mild alternative."),
            ],
            confidence=0.85,
            key_evidence_cited=["E_169"],
            missing_evidence_to_query=[],
            reasoning="Consistent with allergic sinusitis.",
        )
        spec_resp = SpecialistLLMSchema(
            top_diagnoses=[
                LLMDifferentialPick(condition="Allergic sinusitis", probability=0.90, rationale="ENT alignment."),
            ],
            confidence=0.90,
            key_evidence_cited=["E_169"],
            missing_evidence_to_query=[],
            reasoning="Clear allergic pattern.",
        )
        ref_resp = ReferralLLMSchema(
            urgency=UrgencyLevel.ROUTINE,
            destination=CareDestination.GP,
            red_flags_detected=[],
            rationale="Non-emergent outpatient care.",
            escalation_advice="Follow up if symptoms worsen.",
        )
        exp_resp = ExplainerLLMSchema(
            summary="Assessment points to Allergic sinusitis.",
            why_this_diagnosis="Reported nasal/throat itching aligns.",
            evidence_used=["E_169"],
            ruled_out_conditions=["URTI"],
            urgency_and_next_steps="Routine GP visit.",
            grounded_evidence_codes=["E_169"],
        )
        stub = _StubOpenAIClient([gp_resp, spec_resp, ref_resp, exp_resp])
        pipeline_llm = DiagnosticPipeline(
            decoder=self.decoder,
            engine=self.engine,
            llm_client=OpenAIStructuredClient(client=stub),
            use_llm=True,
        )
        sim2 = PatientSimulator(self.sample_patient, decoder=self.decoder)
        state_llm = pipeline_llm.run_patient(sim2, confidence_threshold=0.50, max_turns=3)
        self.assertTrue(state_llm.completed)
        self.assertEqual(state_llm.consultation.fusion_method, "openai_gp_specialist_ml_fusion")
        self.assertEqual(state_llm.referral.source, "openai")
        self.assertEqual(state_llm.explanation.source, "openai")


if __name__ == "__main__":
    unittest.main()

