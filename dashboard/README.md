# Road Safety Intelligence dashboard

A read-only add-on to the capstone. Copy this `dashboard` folder into the project
folder, next to `part1` ... `part4`.

## Run on Windows (Python 3.10 or newer)

Double-click `run_dashboard.bat`, or in a terminal opened in this folder:

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-dashboard.txt
    .venv\Scripts\python -m streamlit run app.py

Then open http://localhost:8501. No Groq key or `.env` file is needed. The fonts load
from Google Fonts when online and fall back to Windows fonts offline.

## What it reads

| Content | Source |
|---|---|
| Records, filters, charts | `part1/cleaned_data.csv` (falls back to the copies in part2-4) |
| Model metrics | tables and text in `part2/README.md`, `part3/README.md` |
| Saved plots | `part2/plots/` |
| LLM assessments | `part4/README.md` |
| Rubric, schema, PII check | `part4/prompts.py`, `schema.py`, `guardrails.py` |

No model is trained or loaded and no file is written.

## Values the dashboard calculates itself

Counts, shares and averages from the CSV; 95% intervals and funnel limits; accuracy,
precision, recall and F1 from the recorded confusion matrix; and the "always not fatal"
accuracy from that matrix's totals.

If the project lives elsewhere, set `ROAD_PROJECT_ROOT` to its folder before running.
