"""
Agentic Diagnostic Assistant - Multi-Agent Triage & Consultation UI
===================================================================
Streamlit application backed by `DiagnosticPipeline`:
  Patient Input -> Intake Agent <-> Consultation Agents (GP + Specialist)
                -> Referral Agent -> Explainer Agent -> Audit Log

Supports:
1. Interactive Patient Mode: live follow-up questions (binary, numeric scale,
   categorical, multi-choice) with fused GP + specialist updates, referral
   routing (Self-Care, GP, Specialist, ER), plain-language explanation, and
   full JSON audit export.
2. DDXPlus Benchmark Mode: step-by-step or auto-run consultation on sample
   records from data/processed/ddxplus_train_10k.csv.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine
from src.intake_agent import IntakeAgent, PatientSimulator
from src.llm_client import OpenAIStructuredClient
from src.pipeline import DiagnosticPipeline
from src.schemas import PipelineState, map_severity_to_triage


BASE_DIR = Path(__file__).resolve().parent

COMMON_CHIEF_COMPLAINTS: List[Tuple[str, str]] = [
    ("E_201", "Cough"),
    ("E_91", "Fever"),
    ("E_53", "Pain"),
    ("E_121", "Headache"),
    ("E_66", "Shortness of breath"),
    ("E_181", "Runny nose / nasal congestion"),
    ("E_169", "Itchy nose or throat"),
    ("E_129", "Skin rash / lesions"),
]


st.set_page_config(
    page_title="Agentic Diagnostic Assistant",
    page_icon=":material/stethoscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_diagnostic_core() -> Tuple[DDXPlusDecoder, DiagnosticEngine]:
    decoder = DDXPlusDecoder(
        evidences_path=BASE_DIR / "data" / "raw" / "release_evidences.json",
        conditions_path=BASE_DIR / "data" / "raw" / "release_conditions.json",
    )
    engine = DiagnosticEngine(
        decoder=decoder,
        model_path=BASE_DIR / "models" / "diagnostic_model.joblib",
    )
    return decoder, engine


@st.cache_data(max_entries=2)
def load_sample_patients() -> pd.DataFrame:
    return pd.read_csv(BASE_DIR / "data" / "processed" / "ddxplus_train_10k.csv")


@st.cache_data(max_entries=2)
def build_chief_complaint_catalog(_decoder: DDXPlusDecoder) -> List[Tuple[str, str]]:
    """Builds a sorted list of (code, human-readable label) for top-level acute symptoms."""
    options: List[Tuple[str, str]] = []
    for code, meta in _decoder.evidences.items():
        if meta.get("is_antecedent", False):
            continue
        parent = meta.get("code_question")
        if parent and parent != code:
            continue
        question = str(meta.get("question_en", code)).strip()
        options.append((code, f"{question} ({code})"))
    options.sort(key=lambda item: item[1].lower())
    return options


def init_session_defaults() -> None:
    st.session_state.setdefault("pipeline_state", None)
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("trajectory", [])
    st.session_state.setdefault("selected_quick_code", "E_201")
    st.session_state.setdefault("sim_state", None)
    st.session_state.setdefault("sim_messages", [])
    st.session_state.setdefault("sim_trajectory", [])
    st.session_state.setdefault("sim_ground_truth", "")
    st.session_state.setdefault("sim_evidences_set", set())


def build_pipeline(
    decoder: DDXPlusDecoder,
    engine: DiagnosticEngine,
    policy: str,
    use_red_flag_boost: bool,
    use_gating: bool,
    use_llm: bool,
    openai_model: str,
    api_key: Optional[str],
) -> DiagnosticPipeline:
    intake_agent = IntakeAgent(
        engine=engine,
        decoder=decoder,
        use_red_flag_boost=use_red_flag_boost,
        question_policy=policy,
        use_prerequisite_gating=use_gating,
    )
    llm_client = OpenAIStructuredClient(model=openai_model, api_key=api_key or None)
    return DiagnosticPipeline(
        decoder=decoder,
        engine=engine,
        intake_agent=intake_agent,
        llm_client=llm_client,
        use_llm=use_llm,
        openai_model=openai_model,
    )


def render_question_controls(
    question: Dict[str, Any],
    turn_idx: int,
    key_prefix: str = "live",
) -> Optional[Tuple[List[str], str]]:
    """Renders dynamic answer widgets for a follow-up question and returns (tokens, answer_text)."""
    q_code = question["code"]
    is_numeric = question["is_numeric_scale"]
    options_map = question["options_map"]
    data_type = question["data_type"]

    with st.container(border=True):
        kind_tag = (
            "Medical history / risk factor"
            if question.get("is_antecedent")
            else "Follow-up symptom question"
        )
        st.caption(
            f"Turn {turn_idx} · {kind_tag} · Expected info gain: {question['expected_info_gain']:.4f} bits"
        )
        st.markdown(f"### {question['question_en']}")

        if is_numeric and question["numeric_range"]:
            min_v, max_v = question["numeric_range"]
            val = st.slider(
                "Select level on scale",
                min_value=int(min_v),
                max_value=int(max_v),
                value=int((min_v + max_v) // 2),
                key=f"{key_prefix}_num_{turn_idx}_{q_code}",
            )
            with st.container(horizontal=True):
                if st.button("Confirm rating", type="primary", key=f"{key_prefix}_sub_num_{turn_idx}_{q_code}"):
                    return [f"{q_code}_@_{val}"], f"Scale {val}/{int(max_v)}"
                if st.button("No / Not applicable", key=f"{key_prefix}_no_num_{turn_idx}_{q_code}"):
                    return [], "No / Not applicable"

        elif options_map and data_type == "M":
            keys = list(options_map.keys())
            selected_keys = st.multiselect(
                "Select all that apply",
                options=keys,
                format_func=lambda k: options_map[k],
                key=f"{key_prefix}_multi_{turn_idx}_{q_code}",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Confirm selection",
                    type="primary",
                    disabled=len(selected_keys) == 0,
                    key=f"{key_prefix}_sub_m_{turn_idx}_{q_code}",
                ):
                    tokens = [f"{q_code}_@_{k}" for k in selected_keys]
                    labels = ", ".join(options_map[k] for k in selected_keys)
                    return tokens, labels
                if st.button("None of the above / No", key=f"{key_prefix}_no_m_{turn_idx}_{q_code}"):
                    return [], "None of the above / No"

        elif options_map:
            keys = list(options_map.keys())
            selected_key = st.selectbox(
                "Choose the closest match",
                options=keys,
                format_func=lambda k: options_map[k],
                key=f"{key_prefix}_cat_{turn_idx}_{q_code}",
            )
            with st.container(horizontal=True):
                if st.button("Confirm choice", type="primary", key=f"{key_prefix}_sub_c_{turn_idx}_{q_code}"):
                    return [f"{q_code}_@_{selected_key}"], options_map[selected_key]
                if st.button("None / No", key=f"{key_prefix}_no_c_{turn_idx}_{q_code}"):
                    return [], "No"

        else:
            with st.container(horizontal=True):
                if st.button(
                    "Yes, I have this",
                    type="primary",
                    icon=":material/check:",
                    key=f"{key_prefix}_yes_{turn_idx}_{q_code}",
                ):
                    return [q_code], "Yes"
                if st.button("No", icon=":material/close:", key=f"{key_prefix}_no_{turn_idx}_{q_code}"):
                    return [], "No"

    return None


def render_right_panel(state: PipelineState, trajectory: List[Dict[str, Any]]) -> None:
    consult = state.consultation
    diff = consult.fused_differential if consult else []
    top = diff[0] if diff else None

    with st.container(horizontal=True):
        st.metric("Top candidate", top.condition if top else "N/A")
        st.metric("Confidence", f"{top.probability_percent}%" if top else "0%")
        st.metric("Follow-up turns", f"{state.turn} / {state.max_turns}")
        if state.referral:
            st.metric("Care routing", f"{state.referral.urgency.value} · {state.referral.destination.value}")
        else:
            st.metric("Severity tier", f"{top.severity}/5" if top else "-")

    with st.container(border=True):
        st.subheader("Fused differential diagnosis")
        if consult:
            st.caption(f"Fusion method: `{consult.fusion_method}`")
        for rank, item in enumerate(diff[:5], 1):
            triage = map_severity_to_triage(item.severity)
            st.markdown(
                f"**{rank}. {item.condition}** — `{item.probability_percent}%` · "
                f"ICD-10 `{item.icd10}` · Severity `{item.severity}/5` "
                f"({triage['urgency'].value} → {triage['destination'].value})"
            )
            st.progress(min(1.0, max(0.0, float(item.probability))))

    if consult and consult.opinions:
        with st.expander("Consultation agents (GP + specialist opinions)", expanded=False):
            for op in consult.opinions:
                st.markdown(f"**{op.role}** (`{op.source}`, confidence `{round(op.confidence * 100, 1)}%`)")
                if op.reasoning:
                    st.caption(op.reasoning)
                for pick in op.top_diagnoses[:3]:
                    st.write(f"- {pick.condition}: {pick.probability_percent}%")

    if len(trajectory) > 1:
        with st.container(border=True):
            st.subheader("Diagnostic confidence over turns")
            st.line_chart(pd.DataFrame(trajectory).set_index("Turn"))

    with st.expander("Recorded evidence & audit trail", expanded=False):
        st.markdown("**Confirmed positives**")
        if state.patient.confirmed_positives:
            for item in state.patient.confirmed_positives:
                st.write(f"- `{item.code}` {item.clinical_text}")
        else:
            st.caption("None recorded.")

        st.markdown("**Denied symptoms (pertinent negatives)**")
        if state.patient.confirmed_negatives:
            for item in state.patient.confirmed_negatives:
                st.write(f"- `{item.code}` {item.question_en}")
        else:
            st.caption("None denied.")

        if state.audit_log:
            st.markdown("**Audit log**")
            audit_rows = [
                {
                    "Step": ev.step,
                    "Actor": ev.actor,
                    "Summary": ev.summary,
                    "Timestamp": ev.timestamp,
                }
                for ev in state.audit_log
            ]
            st.dataframe(pd.DataFrame(audit_rows), hide_index=True)


def render_final_outputs(state: PipelineState) -> None:
    referral = state.referral
    explanation = state.explanation
    consult = state.consultation

    if referral and consult:
        with st.container(border=True):
            st.success(
                f"Consultation complete ({state.stopped_reason.replace('_', ' ')}). "
                f"Top diagnosis: **{consult.top_diagnosis}** ({round(consult.confidence * 100, 1)}%)."
            )
            with st.container(horizontal=True):
                st.metric("Urgency level", referral.urgency.value)
                st.metric("Care destination", referral.destination.value)
                st.metric("Severity tier", f"{referral.severity_tier}/5")
                if explanation:
                    st.metric("Grounding faithfulness", f"{round(explanation.faithfulness_score * 100)}%")

            if referral.red_flags_detected:
                st.warning("Red-flag signals detected: " + "; ".join(referral.red_flags_detected))
            st.write(f"**Referral rationale:** {referral.rationale}")
            st.write(f"**Escalation guidance:** {referral.escalation_advice}")

    if explanation:
        with st.container(border=True):
            st.subheader("Plain-language explanation")
            st.write(explanation.summary)
            st.markdown("**Why this assessment**")
            st.write(explanation.why_this_diagnosis)
            st.markdown("**Next steps**")
            st.write(explanation.urgency_and_next_steps)
            st.caption(explanation.limitations_disclaimer)

            with st.expander("Full pipeline audit JSON"):
                json_str = state.model_dump_json(indent=2)
                st.code(json_str[:4000] + ("\n..." if len(json_str) > 4000 else ""), language="json")
                st.download_button(
                    "Download full audit JSON",
                    data=json_str,
                    file_name=f"{state.patient.patient_id.lower()}_audit.json",
                    mime="application/json",
                    icon=":material/download:",
                )


# -----------------------------------------------------------------------------
# App Execution
# -----------------------------------------------------------------------------
init_session_defaults()

st.title("Agentic Diagnostic Assistant")
st.caption("Intake → GP & Specialist Consultation (confidence loop) → Referral → Explainer.")

decoder, engine = load_diagnostic_core()
chief_catalog = build_chief_complaint_catalog(decoder)
catalog_codes = [c for c, _ in chief_catalog]
catalog_labels = dict(chief_catalog)

with st.sidebar:
    st.header("Pipeline settings")
    mode = st.segmented_control(
        "Mode",
        options=["Interactive patient", "DDXPlus benchmark"],
        default="Interactive patient",
    )

    st.subheader("OpenAI agent settings")
    use_llm = st.toggle(
        "Enable OpenAI consultation, referral & explainer",
        value=bool(os.getenv("OPENAI_API_KEY")),
    )
    openai_model = st.selectbox(
        "OpenAI model",
        options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1-nano"],
        disabled=not use_llm,
    )
    user_api_key = st.text_input(
        "OPENAI_API_KEY (optional override)",
        type="password",
        placeholder="Uses env OPENAI_API_KEY if blank",
        disabled=not use_llm,
    )
    effective_key = user_api_key.strip() or os.getenv("OPENAI_API_KEY")
    if use_llm and effective_key:
        st.caption(f"Status: OpenAI active (`{openai_model}`)")
    elif use_llm:
        st.caption("Status: No API key found — using calibrated ML/rule fallback.")
    else:
        st.caption("Status: Offline calibrated ML/rule mode.")

    st.divider()
    st.subheader("Intake & loop controls")
    confidence_threshold = st.slider("Confidence threshold (τ)", 0.50, 0.95, 0.80, 0.05)
    max_turns = st.slider("Maximum follow-up questions", 3, 15, 10, 1)
    policy = st.selectbox(
        "Question selection policy",
        options=["information_gain", "heuristic", "random"],
        format_func=lambda p: {
            "information_gain": "Information gain (EIG)",
            "heuristic": "Frequency heuristic",
            "random": "Random baseline",
        }[p],
    )
    use_red_flag_boost = st.toggle("Red-flag safety boost", value=True)
    use_gating = st.toggle("Prerequisite symptom gating", value=True)

pipeline = build_pipeline(
    decoder=decoder,
    engine=engine,
    policy=policy,
    use_red_flag_boost=use_red_flag_boost,
    use_gating=use_gating,
    use_llm=use_llm,
    openai_model=openai_model,
    api_key=effective_key,
)

if mode == "Interactive patient":
    with st.container(border=True):
        st.subheader("Start a patient consultation")
        st.write("Quick-pick a common symptom or search all DDXPlus presenting complaints:")

        pill_map = {label: code for code, label in COMMON_CHIEF_COMPLAINTS}
        picked_pill = st.pills(
            "Common chief complaints",
            options=list(pill_map.keys()),
            default=None,
            label_visibility="collapsed",
        )
        if picked_pill:
            st.session_state.selected_quick_code = pill_map[picked_pill]

        default_code = st.session_state.selected_quick_code
        default_idx = catalog_codes.index(default_code) if default_code in catalog_codes else 0

        with st.form("patient_intake_form", border=False):
            col_age, col_sex, col_cc = st.columns([1, 1, 3])
            with col_age:
                age = st.number_input("Age", min_value=0, max_value=110, value=35)
            with col_sex:
                sex = st.segmented_control("Sex", options=["M", "F"], default="M")
            with col_cc:
                init_code = st.selectbox(
                    "Primary presenting complaint",
                    options=catalog_codes,
                    index=default_idx,
                    format_func=lambda c: catalog_labels.get(c, c),
                )

            with st.container(horizontal=True, horizontal_alignment="right"):
                submitted = st.form_submit_button(
                    "Start follow-up consultation",
                    type="primary",
                    icon=":material/play_arrow:",
                )

        if submitted:
            state = pipeline.init_state(
                age=int(age),
                sex=sex or "M",
                initial_evidence=init_code,
                patient_id="LIVE-PATIENT",
                confidence_threshold=confidence_threshold,
                max_turns=max_turns,
                run_initial_consult=True,
            )
            init_text = decoder.decode_token(init_code)["question_en"]
            top_p = state.consultation.fused_differential[0].probability_percent if state.consultation else 0.0
            st.session_state.pipeline_state = state
            st.session_state.chat_messages = [
                {"role": "user", "content": f"Age {int(age)}, Sex {sex or 'M'}. Primary symptom: {init_text}"}
            ]
            st.session_state.trajectory = [{"Turn": 0, "Top-1 Confidence (%)": top_p}]
            if state.consultation and not state.consultation.needs_more_intake:
                state.stopped_reason = "confidence_threshold_reached"
                pipeline.finalize(state)
            st.rerun()

    state: Optional[PipelineState] = st.session_state.pipeline_state
    if state is None:
        st.info("Enter patient details and click **Start follow-up consultation** to begin.")
    else:
        col_chat, col_right = st.columns([3, 2])
        with col_chat:
            with st.container(horizontal=True, horizontal_alignment="distribute"):
                st.subheader("Follow-up consultation")
                if st.button("Reset session", icon=":material/refresh:"):
                    st.session_state.pipeline_state = None
                    st.session_state.chat_messages = []
                    st.session_state.trajectory = []
                    st.rerun()

            for msg in st.session_state.chat_messages:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            if not state.completed:
                next_q = pipeline.next_intake_question(state, policy=policy, use_prerequisite_gating=use_gating)
                if next_q is None:
                    state.stopped_reason = "no_further_questions"
                    pipeline.finalize(state)
                    st.rerun()
                else:
                    result = render_question_controls(next_q, state.turn + 1, key_prefix="live")
                    if result is not None:
                        sel_tokens, ans_text = result
                        st.session_state.chat_messages.append(
                            {"role": "assistant", "content": next_q["question_en"]}
                        )
                        st.session_state.chat_messages.append({"role": "user", "content": ans_text})
                        pipeline.apply_answer(
                            state=state,
                            question=next_q,
                            selected_tokens=sel_tokens,
                            answer_text=ans_text,
                            run_consult=True,
                        )
                        top_p = (
                            state.consultation.fused_differential[0].probability_percent
                            if state.consultation
                            else 0.0
                        )
                        st.session_state.trajectory.append(
                            {"Turn": state.turn, "Top-1 Confidence (%)": top_p}
                        )
                        st.rerun()
            else:
                render_final_outputs(state)

        with col_right:
            render_right_panel(state, st.session_state.trajectory)

else:
    df_samples = load_sample_patients()
    with st.container(border=True):
        st.subheader("DDXPlus benchmark simulation")
        col_idx, col_btns = st.columns([3, 2])
        with col_idx:
            patient_idx = st.number_input(
                "Sample patient index (0 – 9999)",
                min_value=0,
                max_value=len(df_samples) - 1,
                value=0,
                step=1,
            )
        row = df_samples.iloc[int(patient_idx)]
        st.caption(
            f"Ground truth: **{row['PATHOLOGY']}** · Age {row['AGE']} · Sex {row['SEX']} · "
            f"Chief complaint: {decoder.decode_token(str(row['INITIAL_EVIDENCE']))['question_en']}"
        )

        with col_btns:
            with st.container(horizontal=True):
                if st.button("Load patient", type="primary", icon=":material/person:"):
                    sim = PatientSimulator(row, decoder=decoder)
                    state = pipeline.init_state(
                        age=sim.age,
                        sex=sim.sex,
                        initial_evidence=sim.initial_evidence,
                        patient_id=f"DDX-{int(patient_idx):04d}",
                        confidence_threshold=confidence_threshold,
                        max_turns=max_turns,
                        run_initial_consult=True,
                    )
                    top_p = state.consultation.fused_differential[0].probability_percent if state.consultation else 0.0
                    st.session_state.sim_state = state
                    st.session_state.sim_ground_truth = sim.pathology
                    st.session_state.sim_evidences_set = sim.evidences_set
                    st.session_state.sim_messages = [
                        {
                            "role": "user",
                            "content": f"Patient #{int(patient_idx)} (Age {sim.age}, {sim.sex}). "
                            f"Chief complaint: {decoder.decode_token(sim.initial_evidence)['question_en']}",
                        }
                    ]
                    st.session_state.sim_trajectory = [{"Turn": 0, "Top-1 Confidence (%)": top_p}]
                    if state.consultation and not state.consultation.needs_more_intake:
                        state.stopped_reason = "confidence_threshold_reached"
                        pipeline.finalize(state)
                    st.rerun()

                if st.button("Auto-run full pipeline", icon=":material/fast_forward:"):
                    sim = PatientSimulator(row, decoder=decoder)
                    state = pipeline.run_patient(
                        patient_sim=sim,
                        confidence_threshold=confidence_threshold,
                        max_turns=max_turns,
                        patient_id=f"DDX-{int(patient_idx):04d}",
                    )
                    msgs = [
                        {
                            "role": "user",
                            "content": f"Patient #{int(patient_idx)} (Age {sim.age}, {sim.sex}). "
                            f"Chief complaint: {decoder.decode_token(sim.initial_evidence)['question_en']}",
                        }
                    ]
                    traj = [{"Turn": 0, "Top-1 Confidence (%)": 0.0}]
                    for t in state.intake_turns:
                        msgs.append({"role": "assistant", "content": t.question_text})
                        msgs.append({"role": "user", "content": t.answer_text})
                        traj.append({"Turn": t.turn, "Top-1 Confidence (%)": round(t.confidence_after * 100, 2)})

                    st.session_state.sim_state = state
                    st.session_state.sim_ground_truth = sim.pathology
                    st.session_state.sim_evidences_set = sim.evidences_set
                    st.session_state.sim_messages = msgs
                    st.session_state.sim_trajectory = traj
                    st.rerun()

    sim_state: Optional[PipelineState] = st.session_state.sim_state
    if sim_state is not None:
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader(f"Simulation transcript (Ground truth: {st.session_state.sim_ground_truth})")
            for msg in st.session_state.sim_messages:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

            if not sim_state.completed:
                next_q = pipeline.next_intake_question(
                    sim_state, policy=policy, use_prerequisite_gating=use_gating
                )
                if next_q is None:
                    sim_state.stopped_reason = "no_further_questions"
                    pipeline.finalize(sim_state)
                    st.rerun()
                else:
                    with st.container(border=True):
                        st.markdown(f"**Next question:** {next_q['question_en']}")
                        if st.button("Answer from patient profile", type="primary", icon=":material/step_over:"):
                            temp_sim = PatientSimulator(
                                {
                                    "AGE": sim_state.patient.age,
                                    "SEX": sim_state.patient.sex,
                                    "PATHOLOGY": st.session_state.sim_ground_truth,
                                    "INITIAL_EVIDENCE": sim_state.patient.initial_evidence,
                                    "EVIDENCES": list(st.session_state.sim_evidences_set),
                                },
                                decoder=decoder,
                            )
                            ans = temp_sim.answer_question(next_q["code"])
                            tokens = [ans["confirmed_token"]] if ans["is_present"] and ans["confirmed_token"] else []
                            st.session_state.sim_messages.append(
                                {"role": "assistant", "content": next_q["question_en"]}
                            )
                            st.session_state.sim_messages.append(
                                {"role": "user", "content": ans["answer_text"]}
                            )
                            pipeline.apply_answer(
                                state=sim_state,
                                question=next_q,
                                selected_tokens=tokens,
                                answer_text=ans["answer_text"],
                                run_consult=True,
                            )
                            top_p = (
                                sim_state.consultation.fused_differential[0].probability_percent
                                if sim_state.consultation
                                else 0.0
                            )
                            st.session_state.sim_trajectory.append(
                                {"Turn": sim_state.turn, "Top-1 Confidence (%)": top_p}
                            )
                            st.rerun()
            else:
                gt = st.session_state.sim_ground_truth
                pred = sim_state.consultation.top_diagnosis if sim_state.consultation else "Unknown"
                st.info(
                    f"Ground truth: **{gt}** · Predicted: **{pred}** "
                    f"({'Top-1 Match' if pred == gt else 'Mismatch'})"
                )
                render_final_outputs(sim_state)

        with col_right:
            render_right_panel(sim_state, st.session_state.sim_trajectory)
