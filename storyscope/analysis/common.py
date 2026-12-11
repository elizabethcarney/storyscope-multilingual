"""Shared definitions for the analysis modules. Paths are relative to the repository root."""

from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

# The eight analysed features (order fixes the order of the permutation tests, and so their random draws).
FEATURES = {
    "PER_DIA_001": "Dialogue proportion",
    "SET_LOC_011": "Location variety",
    "STY_ALL_017": "Allusion density",
    "TMP_ORD_010": "Chronological discontinuity",
    "PLT_STR_003": "Subplot density",
    "PLT_MOR_002": "Moral stance",
    "AGENT_EMO_009": "Emotion expression",
    "SIT_MET_002": "Direct address",
}
ORDERED = {"PER_DIA_001", "SET_LOC_011", "STY_ALL_017", "TMP_ORD_010", "PLT_STR_003"}
LANGUAGES = ("english", "kannada", "mandarin")
SOURCES = ("gpt", "claude")

# Candidate annotators and the prompt-level filter each one produced.
ANNOTATORS = {
    "haiku": {"model": "claude-haiku-5-5", "filter": "data/prompt_level_filter_5vote_haiku.json"},
    "mini": {"model": "gpt-5.4-mini", "filter": "data/prompt_level_filter_5vote.json"},
}
CHOICE_FILE = "data/annotator_choice.json"
IDS_FILE = "data/selected_ids_100.json"
RESULTS_DIR = "outputs/results"
TAXONOMY_FILE = "data/taxonomy.json"


def load_taxonomy(path: str = TAXONOMY_FILE) -> dict:
    """{feature_id: feature definition}."""
    tax = json.load(open(path, encoding="utf-8"))["feature_taxonomy"]
    return {f["id"]: f for dim in tax.values()
            for aspect in dim.get("aspects", {}).values() for f in aspect["features"]}


def value_index(allowed: list, value) -> int | None:
    """Position of a value in the feature's allowed values; None for off-list values such as "n/a".

    Numbered values match on their leading number, so 3, "3.0" and "3 - several..." are the same.
    """
    allowed = [str(a) for a in allowed]
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s in allowed:
        return allowed.index(s)
    m = re.match(r"\d+", s)
    return next((i for i, a in enumerate(allowed)
                 if m and re.match(r"\d+", a) and re.match(r"\d+", a).group() == m.group()), None)


def write_csv(path, header: list, rows: list) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def load_ids(path: str = IDS_FILE) -> list:
    return json.load(open(path, encoding="utf-8"))["all"]


def load_labels(annotator: str) -> dict:
    """{(language, source, prompt_id): features} for one annotator's reasoning-mode run."""
    out = {}
    for lang in LANGUAGES:
        for source in SOURCES:
            for path in glob.glob(f"outputs/features_{lang}_reasoning_{annotator}/{source}/*.features.json"):
                doc = json.load(open(path, encoding="utf-8"))
                out[(lang, source, int(doc["prompt_id"]))] = doc["features"]
    return out


def load_dropped(annotator: str) -> dict:
    """{feature_id: set of prompt IDs the annotator's prompt-level filter removes}."""
    path = ANNOTATORS[annotator]["filter"]
    return {f: set(v) for f, v in json.load(open(path, encoding="utf-8"))["dropped"].items()}


def load_choice(path: str = CHOICE_FILE) -> dict:
    """{feature_id: annotator}, as written by storyscope.analysis.annotator_agreement."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run python -m storyscope.analysis.annotator_agreement first")
    return json.load(open(path, encoding="utf-8"))["choice"]
