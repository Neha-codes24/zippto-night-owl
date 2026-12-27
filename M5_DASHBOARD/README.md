# ZIPTTO INTELLIGENCE — AI-Powered Business Decision Platform (`M5_DASHBOARD`)

Enterprise Streamlit + Plotly analytics platform, grounded AI CFO assistant, Night Loss Detector, Free Delivery Experiment Analyzer, and What-If Simulator powered exclusively by the existing **ZIPTTO_PROJECT** cleaned datasets.

## Architecture

```text
Existing ZIPTTO Data (DATA/CLEAN/*.csv + DATA/RAW/cost_sheet.json)
                          ↓
            M5_DASHBOARD/data_engine.py
           (Pandas + In-Memory SQLite Engine)
                          ↓
    ┌──────────┬──────────┼──────────┬──────────┐
    ↓          ↓          ↓          ↓          ↓
Dashboard  AI Chatbot  Loss Det.  Experiment  Simulator
 (app.py) (ai_assistant) (charts)  (data_eng) (simulator)
```

## Module Structure

- `app.py` — Main multi-module Streamlit web platform (`ZIPTTO INTELLIGENCE`)
- `config.py` — Project-relative path resolver (zero Windows-hardcoded paths) & secure `.env` / `st.secrets` loader
- `data_engine.py` — Single-source-of-truth Pandas + SQLite engine connected directly to `../DATA/CLEAN/` & `../DATA/RAW/cost_sheet.json`
- `ai_assistant.py` — Real LLM-backed CFO assistant (Google Gemini / OpenAI REST API grounded strictly on Python/SQL verified metrics, with deterministic 7-part fallback when no key is set)
- `simulator.py` — Order-level What-If Business Simulator (+10%/-5% rider cost, delivery fees, free-delivery share, night expansion up to 7 stores/city, promo guardrails)
- `insights.py` — Automated executive insights & calculated city-by-city recommendations
- `charts.py` — Dark navy SaaS CSS theme & reusable interactive Plotly chart builders
- `tests/test_suite.py` & `tests/TEST_REPORT.md` — Automated verification of 12+ business questions & calculations

## Run Locally

From the `ZIPTTO_PROJECT` root directory:

```powershell
# 1. (Optional) Enable Live LLM synthesis (Gemini or OpenAI)
Copy-Item M5_DASHBOARD\.env.example M5_DASHBOARD\.env
# Edit M5_DASHBOARD\.env and paste GEMINI_API_KEY or OPENAI_API_KEY

# 2. Launch the platform using the project's virtual environment
& ".\.venv\Scripts\streamlit.exe" run M5_DASHBOARD\app.py
```

Run automated verification tests:

```powershell
& ".\.venv\Scripts\python.exe" M5_DASHBOARD\tests\test_suite.py
```

## Public Deployment (Streamlit Community Cloud)

- **Live Public URL:** https://zippto-night-owl.streamlit.app/
- **Repository:** `Neha-codes24/zippto-night-owl`
- **Branch:** `main`
- **Main file path:** `M5_DASHBOARD/app.py`

### Notes
1. **Data Connection:** Automatically resolves `data/CLEAN/` (or `DATA/CLEAN/` / `M1_Data_Quality/CLEAN/`) and `data/raw/cost_sheet.json` from the repository root on both Linux (Streamlit Cloud) and Windows.
2. **Navigation:** Includes both full **Sidebar Navigation** and a synchronized **Top Quick-Navigation Bar** so all 5 core modules (`Main Analytics Dashboard`, `AI CFO Assistant`, `Night Loss Detector`, `Free Delivery Experiment Analyzer`, `What-If Simulator`) plus `City-Wise Intelligence`, `AI Business Insights`, and `12 Questions (Live SQL)` remain accessible on phones and laptops even when the sidebar is collapsed.
3. **Configure Secrets (Optional, Never Hardcode Keys):** In Streamlit Cloud → *App Settings → Secrets*, paste:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
   *(Or `OPENAI_API_KEY = "sk-..."`. Without an API key, Ask Zippto AI automatically runs in Verified Grounded Fallback mode using live dataset calculations.)*
