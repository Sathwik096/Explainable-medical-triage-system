# Agentic Diagnostic Assistant

An autonomous multi-turn clinical diagnostic assistant and explainable medical triage system trained on the **DDXPlus** dataset.

## Key Features

- **Tri-State Diagnostic Engine** (`src/diagnostic_engine.py`): Distinguishes **confirmed**, **denied**, and **unknown** symptoms for 49 DDXPlus pathologies with ICD-10 codes and 5-tier severity ratings.
- **Information Gain Intake Agent** (`src/intake_agent.py`): Selects follow-up questions by Shannon Information Gain ($IG$), enforces parent-child clinical prerequisite rules, and applies an optional red-flag priority boost for Severity 1–2 emergencies.
- **Multi-Agent Consultation & Triage Pipeline** (`src/pipeline.py`): Orchestrates Intake, GP + Specialist consultation fusion (`src/consultation_agents.py`), urgency/destination referral (`src/referral_agent.py`), and plain-language explanation (`src/explainer_agent.py`) with offline fallback when `OPENAI_API_KEY` is unset.
- **Streamlit UI & CLI Tools**: Interactive web interface (`app.py`), terminal intake simulator (`simulate_intake.py`), and single-case inference script (`predict.py`).

---

## Project Structure

```text
Explainable-medical-triage-system/
├── app.py                      # Streamlit multi-agent consultation & benchmark UI
├── predict.py                  # Quick differential diagnosis inference script
├── simulate_intake.py          # Interactive & automated CLI intake simulator
├── run_experiments.py          # Intake policy benchmark runner (uses full test CSV)
├── requirements.txt            # Python dependencies
├── data/
│   ├── raw/
│   │   ├── release_conditions.json
│   │   └── release_evidences.json
│   └── processed/
│       ├── ddxplus_train_10k.csv
│       └── ddxplus_train_10k_decoded.csv
├── models/
│   └── diagnostic_model.joblib # Pre-trained tri-state classifier (scikit-learn 1.9.1)
├── notebooks/                  # Exploration, decoding, baseline, and simulation notebooks
├── scripts/                    # Training and evaluation scripts
├── src/                        # Core diagnostic engine, agents, schemas, and pipeline
└── tests/                      # Unit and integration test suite
```

---

## Installation & Setup

> **Prerequisites**: Python **3.13** (recommended to match the pinned `scikit-learn==1.9.1` model artifact) and Git.

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Sathwik096/Explainable-medical-triage-system.git
   cd Explainable-medical-triage-system
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Optional — Enable Live OpenAI Calls**:
   The app and pipeline run **offline** by default. To enable live LLM consultation and explanations:
   ```powershell
   # Windows (PowerShell):
   $env:OPENAI_API_KEY = "your-api-key-here"
   ```
   ```bash
   # Linux/macOS:
   export OPENAI_API_KEY="your-api-key-here"
   ```

---

## Running the Application

Everything below runs out of the box using `models/diagnostic_model.joblib` and `data/processed/ddxplus_train_10k.csv`:

```bash
# 1. Streamlit Web UI
streamlit run app.py

# 2. Automated CLI patient demo
python simulate_intake.py --patient-index 0

# 3. Interactive CLI consultation
python simulate_intake.py --interactive

# 4. Quick inference check
python predict.py
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Training & Full Benchmarks (Optional)

The full DDXPlus CSVs (`release_train_patients.csv`, `release_validate_patients.csv`, `release_test_patients.csv`) exceed GitHub's 100 MB limit and are excluded via `.gitignore`. They are **not** needed to run the app, CLI tools, or tests. Place them in `data/raw/` only if you want to retrain or run full-split evaluations:

```bash
python scripts/train_partial_model.py
python run_experiments.py
```
