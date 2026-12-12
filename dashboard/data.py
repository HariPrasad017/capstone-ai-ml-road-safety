"""Read-only access to the capstone project. Nothing here writes to disk."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(os.environ.get("ROAD_PROJECT_ROOT") or Path(__file__).resolve().parent.parent)
CSV_CANDIDATES = [
    "part1/cleaned_data.csv", "part2/data/cleaned_data.csv",
    "part3/data/cleaned_data.csv", "part4/data/cleaned_data.csv",
]
REQUIRED = [
    "State Name", "Year", "Month", "Day of Week", "Time of Day", "Accident Severity",
    "Number of Casualties", "Number of Fatalities", "Weather Conditions",
    "Lighting Conditions", "Road Type", "Speed Limit (km/h)",
]


def time_bucket(value):
    """Same hour boundaries as the Part 2 and Part 3 notebooks."""
    try:
        hour = int(str(value).split(":")[0])
    except ValueError:
        return "Unknown"
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


@st.cache_data(show_spinner=False)
def load_records(root: str):
    """Return (dataframe, relative path used, error message)."""
    for rel in CSV_CANDIDATES:
        path = Path(root) / rel
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # unreadable or LFS pointer
            return None, rel, f"Could not read {rel}: {exc}"
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            return None, rel, f"{rel} is missing columns: {', '.join(missing)}"

        # pandas reads the literal string "None" back as NaN; the notebooks restore it.
        for col, fill in (("Traffic Control Presence", "None"), ("Driver License Status", "Unknown")):
            if col in df.columns:
                df[col] = df[col].fillna(fill)
        for col in df.select_dtypes(exclude="number").columns:
            df[col] = df[col].fillna("Unknown")

        df["Time Bucket"] = df["Time of Day"].map(time_bucket)
        df["Hour"] = pd.to_numeric(df["Time of Day"].astype(str).str.split(":").str[0], errors="coerce")
        df["Speed Band"] = _bands(df["Speed Limit (km/h)"], 20)
        if "Driver Age" in df.columns:
            df["Age Band"] = _bands(df["Driver Age"], 10)
        return df, rel, None
    return None, None, "No cleaned_data.csv found. Looked for: " + ", ".join(CSV_CANDIDATES)


def _bands(series, width):
    low = (np.floor(series / width) * width).astype("Int64")
    return low.map(lambda v: "Unknown" if pd.isna(v) else f"{v:03d}-{v + width - 1}")


@st.cache_data(show_spinner=False)
def read_text(root: str, rel: str):
    path = Path(root) / rel
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return ""


def _cells(line):
    return [c.strip().replace("**", "").replace("`", "") for c in line.strip().strip("|").split("|")]


def tables(markdown):
    """All pipe tables in a README as (nearest heading, DataFrame)."""
    found, heading, lines, i = [], "", markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("# ")
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header, rows, i = _cells(line), [], i + 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = _cells(lines[i])
                if len(row) == len(header):
                    rows.append(row)
                i += 1
            found.append((heading, pd.DataFrame(rows, columns=header)))
            continue
        i += 1
    return found


def table(markdown, *columns, heading=""):
    """First table that has all `columns` under a heading containing `heading`."""
    for title, frame in tables(markdown):
        if heading.lower() in title.lower() and set(columns) <= set(frame.columns) and len(frame):
            return frame
    return None


def number(value):
    """First number in a cell ('0.6150 (61.5%)' gives 0.615); NaN for a dash."""
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def find(markdown, pattern):
    match = re.search(pattern, markdown, re.S)
    return match.groups() if match else None


def confusion(markdown):
    """Logistic regression confusion matrix as [[TN, FP], [FN, TP]]."""
    frame = table(markdown, "Predicted Not-Fatal", "Predicted Fatal")
    if frame is None or len(frame) != 2:
        return None
    return [
        [int(number(r["Predicted Not-Fatal"])), int(number(r["Predicted Fatal"]))]
        for _, r in frame.iterrows()
    ]


def llm_records(markdown):
    """The batch-scoring demonstration recorded in part4/README.md."""
    frame = table(markdown, "Input Record", "LLM Assessment JSON")
    if frame is None:
        return []
    out = []
    for _, row in frame.iterrows():
        try:
            result = json.loads(row["LLM Assessment JSON"])
        except json.JSONDecodeError:
            result = {}
        inputs = dict(p.split("=", 1) for p in row["Input Record"].split(", ") if "=" in p)
        out.append({"inputs": inputs, "result": result, "status": row.get("Validation Status", "")})
    return out


def source_object(root: str, rel: str, name: str):
    """Load one object from a project .py file without importing it (no __pycache__)."""
    code = read_text(root, rel)
    if not code:
        return None
    scope = {"__name__": "dashboard_readonly"}
    try:
        exec(compile(code, rel, "exec"), scope)
    except Exception:
        return None
    return scope.get(name)
