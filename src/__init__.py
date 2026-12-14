"""
Agentic Diagnostic Assistant - Source Module
"""

from importlib import import_module
from typing import Any

_EXPORT_MAP = {
    "AuditEvent": ("src.schemas", "AuditEvent"),
    "CareDestination": ("src.schemas", "CareDestination"),
    "ConsultationAgents": ("src.consultation_agents", "ConsultationAgents"),
    "ConsultationResult": ("src.schemas", "ConsultationResult"),
    "DDXPlusDecoder": ("src.decoder", "DDXPlusDecoder"),
    "DiagnosticEngine": ("src.diagnostic_engine", "DiagnosticEngine"),
    "DiagnosticPipeline": ("src.pipeline", "DiagnosticPipeline"),
    "DifferentialCandidate": ("src.schemas", "DifferentialCandidate"),
    "ExplainerAgent": ("src.explainer_agent", "ExplainerAgent"),
    "ExplanationReport": ("src.schemas", "ExplanationReport"),
    "IntakeAgent": ("src.intake_agent", "IntakeAgent"),
    "LLMUnavailableError": ("src.llm_client", "LLMUnavailableError"),
    "OpenAIStructuredClient": ("src.llm_client", "OpenAIStructuredClient"),
    "PatientRecord": ("src.schemas", "PatientRecord"),
    "PatientSimulator": ("src.intake_agent", "PatientSimulator"),
    "PipelineState": ("src.schemas", "PipelineState"),
    "ReferralAgent": ("src.referral_agent", "ReferralAgent"),
    "ReferralDecision": ("src.schemas", "ReferralDecision"),
    "UrgencyLevel": ("src.schemas", "UrgencyLevel"),
    "map_severity_to_triage": ("src.schemas", "map_severity_to_triage"),
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    mod_name, attr_name = _EXPORT_MAP[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
