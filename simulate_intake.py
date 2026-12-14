"""
Interactive & Automated Multi-Turn Intake Simulator
===================================================
Run automated benchmarks on synthetic patients or launch an interactive
interview directly in your terminal.

Usage:
    # 1. Automated simulation on a sample patient:
    python simulate_intake.py --patient-index 0

    # 2. Interactive live patient consultation in the terminal:
    python simulate_intake.py --interactive
"""

import argparse
import sys
import pandas as pd
from src.agent import IntakeAgent, PatientSimulator
from src.decoder import DDXPlusDecoder
from src.diagnostic_engine import DiagnosticEngine


def run_automated_demo(patient_idx: int = 0):
    print(f"\n[+] Loading pre-trained Diagnostic Engine and Patient #{patient_idx}...")
    decoder = DDXPlusDecoder()
    engine = DiagnosticEngine(model_path="models/diagnostic_model.joblib", decoder=decoder)
    agent = IntakeAgent(engine=engine, decoder=decoder)

    df = pd.read_csv("data/processed/ddxplus_train_10k.csv")
    if patient_idx >= len(df):
        print(f"Error: Patient index {patient_idx} out of range (max {len(df)-1})")
        return

    patient_row = df.iloc[patient_idx]
    simulator = PatientSimulator(patient_row, decoder=decoder)

    init_decoded = decoder.decode_token(simulator.initial_evidence)
    print("\n" + "=" * 65)
    print(f"PATIENT #{patient_idx} PROFILE")
    print(f"  Age: {simulator.age} | Sex: {'Male' if simulator.sex == 'M' else 'Female'}")
    print(f"  Ground Truth Pathology: {simulator.pathology}")
    print(f"  Chief Complaint: {simulator.initial_evidence} ({init_decoded['question_en']})")
    print(f"  Total Hidden Evidences: {len(simulator.evidences_list)}")
    print("=" * 65)

    print("\n[+] Starting Multi-Turn Agentic Intake Session...\n")
    summary = agent.run_intake(
        patient_sim=simulator,
        confidence_threshold=0.80,
        max_turns=10,
        verbose=True,
    )

    print("\n" + "=" * 65)
    print(f"INTAKE COMPLETED IN {summary['total_turns']} TURNS")
    print(f"  Stopped Reason: {summary['stopped_reason']}")
    print(f"  Predicted Disease: {summary['predicted_pathology']} ({summary['prediction_confidence']}%)")
    print(f"  Correct Ground Truth? {'YES (Accurate)' if summary['is_top1_correct'] else 'NO'}")
    print("=" * 65)

    triage_report = agent.generate_triage_report(summary)
    print("\n" + triage_report + "\n")


def run_interactive_session():
    print("\n" + "=" * 65)
    print("   AI CLINICAL INTAKE ASSISTANT - LIVE INTERACTIVE SESSION")
    print("=" * 65)
    print("Please answer the following basic details:\n")

    try:
        age_str = input("Enter your age (e.g. 35): ").strip()
        age = int(age_str) if age_str else 35
    except ValueError:
        age = 35

    sex_input = input("Enter your biological sex (M/F) [M]: ").strip().upper()
    sex = "F" if sex_input == "F" else "M"

    print("\nCommon presenting symptoms:")
    print("  1. Cough")
    print("  2. Fever / Chills")
    print("  3. Chest Pain / Body Pain")
    print("  4. Nasal Congestion / Itchy Throat")
    print("  5. Headache")
    choice = input("Select your primary symptom (1-5) [1]: ").strip()
    chief_map = {
        "1": "E_201",  # Cough
        "2": "E_91",   # Fever
        "3": "E_53",   # Pain somewhere
        "4": "E_169",  # Itchy throat/nose
        "5": "E_121",  # Headache
    }
    init_code = chief_map.get(choice, "E_201")

    decoder = DDXPlusDecoder()
    engine = DiagnosticEngine(model_path="models/diagnostic_model.joblib", decoder=decoder)
    agent = IntakeAgent(engine=engine, decoder=decoder)

    confirmed_tokens = [init_code]
    asked_codes = {init_code}
    neg_codes = set()
    confirmed_positives = [decoder.decode_token(init_code)]
    confirmed_negatives = []
    conversation_turns = []

    print(f"\n[+] Intake started for {age}-year-old {'Male' if sex == 'M' else 'Female'}.")
    print(f"    Chief Complaint logged: {decoder.decode_token(init_code)['question_en']}\n")

    max_turns = 10
    for turn in range(1, max_turns + 1):
        diff = agent.get_adjusted_differential(confirmed_tokens, neg_codes, age, sex, top_k=3)
        top = diff[0]
        if top["probability"] >= 0.80:
            print(f"\n[*] Reached high diagnostic confidence ({top['probability_percent']}% for {top['condition']}).")
            break

        next_q = agent.select_next_question(
            confirmed_tokens=confirmed_tokens,
            neg_codes=neg_codes,
            age=age,
            sex=sex,
            asked_codes=asked_codes,
        )
        if not next_q:
            break

        q_code = next_q["code"]
        asked_codes.add(q_code)
        q_text = next_q["question_en"]

        print(f"\n[Question {turn}] {q_text}")

        # Determine appropriate input type (Binary, Numeric Scale, or Categorical Selection)
        is_numeric = next_q["is_numeric_scale"]
        options_map = next_q["options_map"]

        confirmed_token = None
        ans_text = "No"

        if is_numeric and next_q["numeric_range"]:
            min_v, max_v = next_q["numeric_range"]
            ans_str = input(f"Rate on a scale from {int(min_v)} to {int(max_v)} (or 'n' if none) [5]: ").strip().lower()
            if ans_str and not ans_str.startswith("n"):
                try:
                    val_num = int(ans_str)
                except ValueError:
                    val_num = 5
                confirmed_token = f"{q_code}_@_{val_num}"
                ans_text = f"Scale {val_num}/{int(max_v)}"
            else:
                ans_text = "No"

        elif options_map:
            # Display categorical multiple-choice options
            ordered_keys = list(options_map.keys())[:7]  # Show up to 7 distinct options
            for idx, k in enumerate(ordered_keys, 1):
                print(f"    {idx}. {options_map[k]}")
            print("    n. None of the above / No")

            choice_str = input(f"Select your choice (1-{len(ordered_keys)}, or 'n'): ").strip().lower()
            if choice_str and not choice_str.startswith("n"):
                try:
                    choice_idx = int(choice_str) - 1
                    if 0 <= choice_idx < len(ordered_keys):
                        selected_key = ordered_keys[choice_idx]
                        confirmed_token = f"{q_code}_@_{selected_key}"
                        ans_text = options_map[selected_key]
                except ValueError:
                    pass

        else:
            # Standard Binary Yes/No question
            ans = input("Your answer (y/n): ").strip().lower()
            if ans.startswith("y"):
                confirmed_token = q_code
                ans_text = "Yes"
            else:
                ans_text = "No"

        if confirmed_token:
            confirmed_tokens.append(confirmed_token)
            confirmed_positives.append(decoder.decode_token(confirmed_token))
        else:
            neg_codes.add(q_code)
            confirmed_negatives.append(decoder.decode_token(q_code))

        conversation_turns.append({
            "turn": turn,
            "question_code": q_code,
            "question_text": q_text,
            "answer_text": ans_text,
            "is_present": confirmed_token is not None,
            "expected_info_gain": next_q["expected_info_gain"],
        })

    final_diff = agent.get_adjusted_differential(confirmed_tokens, neg_codes, age, sex, top_k=5)
    summary = {
        "patient_age": age,
        "patient_sex": sex,
        "total_turns": len(conversation_turns),
        "stopped_reason": "interview_completed",
        "confirmed_positives_count": len(confirmed_positives),
        "confirmed_negatives_count": len(confirmed_negatives),
        "confirmed_positives": confirmed_positives,
        "confirmed_negatives": confirmed_negatives,
        "final_differential": final_diff,
    }

    report = agent.generate_triage_report(summary)
    print("\n" + report + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Turn Patient Intake Simulator")
    parser.add_argument("--patient-index", type=int, default=0, help="Row index from development dataset")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive user consultation")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_session()
    else:
        run_automated_demo(args.patient_index)
