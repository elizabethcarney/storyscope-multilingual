#!/usr/bin/env python3
"""
Write StoryScope's released feature values for the human stories as per-story feature files.

The values come from the StoryScope feature table (rows with source == "human"). They were
produced by the StoryScope pipeline, not by this repo's annotation runs, and carry no
reasoning or prompt flags.

Usage:
    python -m storyscope.analysis.export_human_features \
        --ids data/selected_ids_100.json --output-dir outputs/features_english_human_100/human
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from storyscope.analysis.common import FEATURES, IDS_FILE, load_ids

REFERENCE = "../storyscope/data/storyscope_features.parquet"


def main():
    parser = argparse.ArgumentParser(description="Export StoryScope's human-story features")
    parser.add_argument("--ids", default=IDS_FILE, help="JSON file whose 'all' list gives the prompt IDs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference", default=REFERENCE, help="StoryScope feature table (parquet)")
    args = parser.parse_args()

    ids = set(load_ids(args.ids))
    feature_ids = sorted(FEATURES)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.reference, columns=["prompt_id", "story_title", "source", *feature_ids])
    df = df[(df.source == "human") & df.prompt_id.astype(int).isin(ids)]
    for r in df.itertuples():
        feats = {f: {"value": (int(getattr(r, f)) if str(getattr(r, f)).isdigit() else getattr(r, f))}
                 for f in feature_ids if getattr(r, f) is not None and str(getattr(r, f)) != "nan"}
        safe = re.sub(r"[^\w]+", "", str(r.story_title))[:40]
        (out / f"prompt_{int(r.prompt_id):05d}__{safe}.features.json").write_text(json.dumps({
            "story_title": r.story_title, "prompt_id": int(r.prompt_id), "author": "human", "features": feats,
            "metadata": {"source": "storyscope_features.parquet (original StoryScope human-story features)"}},
            indent=2, ensure_ascii=False), encoding="utf-8")
    print(len(df), "files written to", out)


if __name__ == "__main__":
    main()
