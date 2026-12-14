"""
Consultation Agents (GP + Domain Specialists, Fused)
====================================================
Implements the Review-2 multi-agent consultation stage:
1. Computes the tri-state statistical prior from DiagnosticEngine.
2. Selects domain specialist roles matched to the top candidate pathologies.
3. Queries General Practitioner + Specialist agents via OpenAI structured outputs
   (or deterministic ML fallback when offline/unconfigured).
4. Fuses GP, Specialist, and ML probabilities into a calibrated differential
   and checks `confidence < tau` to decide whether more intake is needed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.llm_client import LLMUnavailableError, OpenAIStructuredClient
from src.schemas import (
    ConsultationResult,
    DifferentialCandidate,
    PatientRecord,
    SpecialistLLMSchema,
    SpecialistOpinion,
)


SPECIALIST_DOMAIN_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "Cardiopulmonary Specialist",
        (
            "pneumonia",
            "pneumothorax",
            "pulmonary",
            "asthma",
            "bronch",
            "copd",
            "embolism",
            "myocardial",
            "angina",
            "pericarditis",
            "atrial",
            "edema",
            "tuberculosis",
            "whooping",
            "croup",
            "chagas",
        ),
    ),
    (
        "ENT & Infectious Disease Specialist",
        (
            "pharyngitis",
            "sinusitis",
            "rhinosinusitis",
            "urti",
            "laryng",
            "epiglottitis",
            "tonsill",
            "influenza",
            "ebola",
            "hiv",
            "bronchiolitis",
        ),
    ),
    (
        "Gastroenterology Specialist",
        ("gerd", "boerhaave", "pancreat", "inguinal", "hernia", "appendic", "reflux"),
    ),
    (
        "Neurology & Hematology Specialist",
        ("cluster headache", "migraine", "stroke", "anemia", "panic", "sle", "myasthenia"),
    ),
]


def select_specialist_role(top_conditions: List[str]) -> str:
    """Chooses the best-matching clinical specialist persona from top candidate pathologies."""
    joined = " | ".join(c.lower() for c in top_conditions[:5])
    for role, keywords in SPECIALIST_DOMAIN_KEYWORDS:
        if any(kw in joined for kw in keywords):
            return role
    return "Internal Medicine Specialist"


class ConsultationAgents:
    """
    Coordinates GP + Specialist diagnostic agents and fuses their outputs with
    the calibrated tri-state ML prior.
    """

    def __init__(
        self,
        engine: DiagnosticEngine,
        decoder: Optional[DDXPlusDecoder] = None,
        llm_client: Optional[OpenAIStructuredClient] = None,
        use_llm: bool = True,
        ml_weight: float = 0.45,
        gp_weight: float = 0.25,
        specialist_weight: float = 0.30,
    ):
        self.engine = engine
        self.decoder = decoder or engine.decoder
        self.llm_client = llm_client or OpenAIStructuredClient()
        self.use_llm = use_llm
        self.ml_weight = ml_weight
        self.gp_weight = gp_weight
        self.specialist_weight = specialist_weight

    def _build_prompt(
        self,
        role: str,
        patient: PatientRecord,
        ml_candidates: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        system_prompt = (
            f"You are a board-certified {role} participating in a multi-agent clinical "
            "differential diagnosis board. Evaluate ONLY the documented evidence and select "
            "diagnoses strictly from the provided DDXPlus candidate pathology list. "
            "Return concise, calibrated probabilities summing roughly to 1.0."
        )

        pos_lines = [f"- [{p.code}] {p.clinical_text}" for p in patient.confirmed_positives]
        neg_lines = [f"- [{n.code}] {n.question_en} -> Denied" for n in patient.confirmed_negatives]
        cand_lines = [
            f"- {c['condition']} (ML prior: {c['probability_percent']}%, ICD-10: {c['icd10']}, Severity: {c['severity']}/5)"
            for c in ml_candidates[:10]
        ]

        user_prompt = (
            f"Patient: Age {patient.age}, Sex {patient.sex}\n\n"
            f"Confirmed Evidence:\n{chr(10).join(pos_lines) if pos_lines else '- None'}\n\n"
            f"Denied Evidence (Pertinent Negatives):\n{chr(10).join(neg_lines) if neg_lines else '- None'}\n\n"
            f"Top DDXPlus Candidate Pathologies:\n{chr(10).join(cand_lines)}\n\n"
            "Provide your top 1-5 differential diagnoses (exact names from the list above), "
            "your overall confidence (0.0-1.0), key evidence codes cited, and any missing "
            "symptom evidence codes/topics that would disambiguate the top candidates."
        )
        return system_prompt, user_prompt

    def _convert_llm_opinion(
        self,
        role: str,
        parsed: SpecialistLLMSchema,
        valid_conditions: Set[str],
    ) -> SpecialistOpinion:
        canonical_map = {c.lower(): c for c in valid_conditions}
        picks: List[DifferentialCandidate] = []
        total_p = 0.0

        for item in parsed.top_diagnoses:
            matched = canonical_map.get(item.condition.strip().lower())
            if matched is None:
                continue
            meta = self.decoder.decode_condition(matched)
            p = max(0.0, float(item.probability))
            total_p += p
            picks.append(
                DifferentialCandidate(
                    condition=matched,
                    probability=p,
                    icd10=meta["icd10"],
                    severity=max(1, min(5, int(meta.get("severity") or 4))),
                    rationale=item.rationale,
                )
            )

        if picks and total_p > 0:
            for pick in picks:
                pick.probability = round(pick.probability / total_p, 6)

        return SpecialistOpinion(
            role=role,
            top_diagnoses=picks,
            confidence=float(parsed.confidence),
            key_evidence_cited=parsed.key_evidence_cited,
            missing_evidence_to_query=parsed.missing_evidence_to_query,
            reasoning=parsed.reasoning,
            source="openai",
        )

    def _fallback_opinion(
        self,
        role: str,
        patient: PatientRecord,
        ml_candidates: List[Dict[str, Any]],
    ) -> SpecialistOpinion:
        top_picks: List[DifferentialCandidate] = []
        confirmed_base_codes = {t.split("_@_")[0] for t in patient.confirmed_tokens}
        asked_set = set(patient.asked_codes)
        missing_codes: List[str] = []

        for idx, c in enumerate(ml_candidates[:5]):
            cond_meta = self.decoder.conditions.get(c["condition"], {})
            cond_syms = list(cond_meta.get("symptoms", {}).keys())
            matched_syms = [s for s in cond_syms if s in confirmed_base_codes]
            if idx < 2:
                for s in cond_syms:
                    if s not in asked_set and s not in missing_codes:
                        missing_codes.append(s)
                        if len(missing_codes) >= 4:
                            break

            rationale = (
                f"{role} review: aligns with {len(matched_syms)} confirmed symptom(s) "
                f"and statistical prior ({c['probability_percent']}%)."
            )
            top_picks.append(
                DifferentialCandidate(
                    condition=c["condition"],
                    probability=float(c["probability"]),
                    icd10=c["icd10"],
                    severity=max(1, min(5, int(c.get("severity") or 4))),
                    rationale=rationale,
                )
            )

        top_conf = float(ml_candidates[0]["probability"]) if ml_candidates else 0.0
        return SpecialistOpinion(
            role=role,
            top_diagnoses=top_picks,
            confidence=top_conf,
            key_evidence_cited=list(confirmed_base_codes),
            missing_evidence_to_query=missing_codes,
            reasoning=f"Calibrated {role} synthesis grounded in tri-state symptom profile.",
            source="ml_fallback",
        )

    def _fuse_opinions(
        self,
        ml_candidates: List[Dict[str, Any]],
        gp_opinion: SpecialistOpinion,
        spec_opinion: SpecialistOpinion,
    ) -> List[DifferentialCandidate]:
        ml_map = {c["condition"]: float(c["probability"]) for c in ml_candidates}
        gp_map = {d.condition: float(d.probability) for d in gp_opinion.top_diagnoses}
        sp_map = {d.condition: float(d.probability) for d in spec_opinion.top_diagnoses}

        active_sources: List[Tuple[Dict[str, float], float]] = [(ml_map, self.ml_weight)]
        if gp_opinion.source == "openai" and gp_map:
            active_sources.append((gp_map, self.gp_weight))
        if spec_opinion.source == "openai" and sp_map:
            active_sources.append((sp_map, self.specialist_weight))

        weight_sum = sum(w for _, w in active_sources) or 1.0
        all_conditions = set(ml_map) | set(gp_map) | set(sp_map)

        fused_scores: Dict[str, float] = {}
        for cond in all_conditions:
            score = sum((src.get(cond, 0.0) * w) for src, w in active_sources) / weight_sum
            if score > 0:
                fused_scores[cond] = score

        norm_total = sum(fused_scores.values()) or 1.0
        rationale_lookup: Dict[str, str] = {}
        for d in spec_opinion.top_diagnoses + gp_opinion.top_diagnoses:
            if d.condition not in rationale_lookup and d.rationale:
                rationale_lookup[d.condition] = d.rationale

        fused_list: List[DifferentialCandidate] = []
        for cond, raw_score in sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True):
            meta = self.decoder.decode_condition(cond)
            fused_list.append(
                DifferentialCandidate(
                    condition=cond,
                    probability=round(raw_score / norm_total, 6),
                    icd10=meta["icd10"],
                    severity=max(1, min(5, int(meta.get("severity") or 4))),
                    rationale=rationale_lookup.get(cond, ""),
                )
            )
        return fused_list

    def consult(
        self,
        patient: PatientRecord,
        confidence_threshold: float = 0.80,
    ) -> ConsultationResult:
        """
        Runs GP + specialist consultation and fuses their diagnoses with the ML prior.
        """
        ml_candidates = self.engine.get_differential(
            confirmed_symptoms=patient.confirmed_tokens,
            denied_symptoms=patient.denied_codes,
            age=patient.age,
            sex=patient.sex,
            top_k=10,
        )
        valid_conditions = set(self.decoder.conditions.keys())
        specialist_role = select_specialist_role([c["condition"] for c in ml_candidates])
        roles = [("General Practitioner", self.gp_weight), (specialist_role, self.specialist_weight)]

        opinions: List[SpecialistOpinion] = []
        can_call_llm = self.use_llm and self.llm_client.is_configured

        for role, _ in roles:
            if can_call_llm:
                try:
                    sys_p, usr_p = self._build_prompt(role, patient, ml_candidates)
                    parsed = self.llm_client.parse_structured(sys_p, usr_p, SpecialistLLMSchema)
                    op = self._convert_llm_opinion(role, parsed, valid_conditions)
                    if op.top_diagnoses:
                        opinions.append(op)
                        continue
                except LLMUnavailableError:
                    pass
            opinions.append(self._fallback_opinion(role, patient, ml_candidates))

        gp_op, spec_op = opinions[0], opinions[1]
        fused = self._fuse_opinions(ml_candidates, gp_op, spec_op)

        top_diag = fused[0].condition if fused else "Unknown"
        top_conf = float(fused[0].probability) if fused else 0.0

        focus_symptoms: List[str] = []
        for op in opinions:
            for item in op.missing_evidence_to_query:
                if item not in focus_symptoms:
                    focus_symptoms.append(item)

        used_openai = any(op.source == "openai" for op in opinions)
        fusion_method = "openai_gp_specialist_ml_fusion" if used_openai else "ml_calibrated_synthesis"

        return ConsultationResult(
            opinions=opinions,
            fused_differential=fused[:5],
            top_diagnosis=top_diag,
            confidence=round(top_conf, 4),
            fusion_method=fusion_method,
            recommended_focus_symptoms=focus_symptoms[:6],
            needs_more_intake=top_conf < confidence_threshold,
        )

