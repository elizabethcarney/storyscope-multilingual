#!/usr/bin/env python3
"""
Estimate token usage for feature application.

Input tokens are counted from the actual per-dimension prompts. Output is estimated by
serializing a plausible JSON answer (first allowed value per feature) for each dimension.
Calls no model.

Usage:
    python -m storyscope.feature_application.estimate_feature_tokens <stories.parquet> [--taxonomy data/taxonomy.json]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from storyscope.feature_application.apply_features import Taxonomy, build_dimension_prompt


def main():
    parser = argparse.ArgumentParser(description="Estimate token usage for feature application")
    parser.add_argument("stories", help="Parquet file with story_* columns")
    parser.add_argument("--taxonomy", default="data/taxonomy.json", help="Path to taxonomy JSON")
    args = parser.parse_args()

    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")

    def count(text):
        return len(enc.encode(text))

    taxonomy = Taxonomy.from_json(args.taxonomy)
    df = pd.read_parquet(args.stories)
    columns = [c for c in df.columns if c.startswith("story_")]

    # Output: one JSON object per dimension; sample answer per feature.
    out_per_story = sum(
        count(json.dumps({f.id: (f.values[0] if f.values else "yes") for f in d.features}, indent=2))
        for d in taxonomy.dimensions)
    print(f"dimensions={len(taxonomy.dimensions)} features={taxonomy.total_features}")
    print("est. output tokens/story (all dims):", out_per_story)

    total_in = 0
    for column in columns:
        per_story = pd.Series([sum(count(build_dimension_prompt(d, story)) for d in taxonomy.dimensions)
                               for story in df[column].dropna()])
        print(f"{column}: n={len(per_story)} input tokens/story mean={per_story.mean():.0f} "
              f"median={per_story.median():.0f} max={per_story.max()}")
        total_in += per_story.mean()
    print(f"mean input tokens/story across sources: {total_in / len(columns):.0f}")


if __name__ == "__main__":
    main()
