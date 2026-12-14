"""
Agent module alias forwarding to src.intake_agent for backward compatibility.
"""

from src.intake_agent import IntakeAgent, PatientSimulator

__all__ = ["IntakeAgent", "PatientSimulator"]
