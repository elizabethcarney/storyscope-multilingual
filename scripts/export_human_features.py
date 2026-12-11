"""Write the original StoryScope feature values for the human stories as per-story feature files.

The values come from ../storyscope/data/storyscope_features.parquet (rows with source == "human"); they were
produced by the StoryScope pipeline, not by this repo's annotation runs, and carry no reasoning or prompt flags.
Usage (repo root): python scripts/export_human_features.py data/selected_ids_100.json outputs/features_english_human_100/human
"""
import json, re, sys
from pathlib import Path
import pandas as pd

FEATURES = ["AGENT_EMO_009", "PER_DIA_001", "PLT_MOR_002", "PLT_STR_003", "SET_LOC_011", "SIT_MET_002", "STY_ALL_017", "TMP_ORD_010"]
ids = set(json.load(open(sys.argv[1]))["all"]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet("../storyscope/data/storyscope_features.parquet", columns=["prompt_id", "story_title", "source", *FEATURES])
df = df[(df.source == "human") & df.prompt_id.astype(int).isin(ids)]
for r in df.itertuples():
    feats = {f: {"value": (int(getattr(r, f)) if str(getattr(r, f)).isdigit() else getattr(r, f))}
             for f in FEATURES if getattr(r, f) is not None and str(getattr(r, f)) != "nan"}
    safe = re.sub(r"[^\w]+", "", str(r.story_title))[:40]
    (out / f"prompt_{int(r.prompt_id):05d}__{safe}.features.json").write_text(json.dumps({
        "story_title": r.story_title, "prompt_id": int(r.prompt_id), "author": "human", "features": feats,
        "metadata": {"source": "storyscope_features.parquet (original StoryScope human-story features)"}}, indent=2, ensure_ascii=False), encoding="utf-8")
print(len(df), "files written to", out)
