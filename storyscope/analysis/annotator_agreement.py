#!/usr/bin/env python3
"""
Choose an annotator for each feature by agreement with StoryScope's released labels.

Each candidate annotator is compared with the original StoryScope feature values on the
English AI stories (GPT and Claude) for the selected prompt IDs. Per feature, the one with
the higher exact agreement is chosen; its labels are then used for every language. Cohen's
kappa is reported alongside but does not decide. The reference labels are model output, so
this measures consistency with the original pipeline, not accuracy.

The scores are also saved to outputs/results/annotator_agreement.csv.

Usage:
    python -m storyscope.analysis.annotator_agreement
"""

from __future__ import annotations

import argparse
import collections
import json

import pandas as pd

from storyscope.analysis.common import (
    ANNOTATORS, CHOICE_FILE, FEATURES, IDS_FILE, RESULTS_DIR, SOURCES,
    load_ids, load_labels, load_taxonomy, value_index, write_csv,
)

REFERENCE = "../storyscope/data/storyscope_features.parquet"


def load_reference(path: str, ids: set, taxonomy: dict) -> dict:
    """{(source, prompt_id, feature_id): value index} for StoryScope's labels of the English AI stories."""
    df = pd.read_parquet(path, columns=["prompt_id", "source", *FEATURES])
    df = df[df.source.isin(SOURCES) & df.prompt_id.astype(int).isin(ids)]
    return {(r["source"], int(r["prompt_id"]), f): value_index(taxonomy[f]["values"], r[f])
            for r in df.to_dict("records") for f in FEATURES}


def agreement(reference: dict, labels: dict, taxonomy: dict, fid: str) -> tuple:
    """(exact agreement, Cohen's kappa, number of stories) for one feature."""
    pairs = []
    for (lang, source, pid), feats in labels.items():
        if lang != "english" or fid not in feats:
            continue
        x = reference.get((source, pid, fid))
        y = value_index(taxonomy[fid]["values"], feats[fid]["value"])
        if x is not None and y is not None:
            pairs.append((x, y))
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    cx = collections.Counter(x for x, _ in pairs)
    cy = collections.Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / n ** 2
    return po, (po - pe) / (1 - pe), n


def main():
    parser = argparse.ArgumentParser(description="Pick an annotator per feature by agreement with StoryScope")
    parser.add_argument("--reference", default=REFERENCE, help="StoryScope feature table (parquet)")
    parser.add_argument("--ids", default=IDS_FILE, help="JSON file whose 'all' list gives the prompt IDs")
    parser.add_argument("--output", default=CHOICE_FILE, help="Where to write the per-feature choice")
    parser.add_argument("--results", default=f"{RESULTS_DIR}/annotator_agreement.csv", help="CSV of the scores")
    args = parser.parse_args()

    taxonomy = load_taxonomy()
    reference = load_reference(args.reference, set(load_ids(args.ids)), taxonomy)
    labels = {a: load_labels(a) for a in ANNOTATORS}

    choice, scores, totals = {}, {}, collections.Counter()
    print(f"{'feature':30s}" + "".join(f"{a:>18s}" for a in ANNOTATORS) + "  chosen")
    for fid, name in FEATURES.items():
        res = {a: agreement(reference, labels[a], taxonomy, fid) for a in ANNOTATORS}
        choice[fid] = max(res, key=lambda a: res[a][0])
        scores[fid] = {a: {"exact": round(r[0], 4), "kappa": round(r[1], 4), "n": r[2]} for a, r in res.items()}
        for a, r in res.items():
            totals[a] += r[0] / len(FEATURES)
        print(f"{name:30s}" + "".join(f"{100 * r[0]:9.0f}% k={r[1]:5.2f}" for r in res.values()) + f"  {choice[fid]}")
    print(f"{'Mean':30s}" + "".join(f"{100 * totals[a]:9.0f}%        " for a in ANNOTATORS))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"rule": "higher exact agreement with StoryScope labels on the English AI stories",
                   "choice": choice, "agreement": scores}, f, indent=2)
    write_csv(args.results,
              ["feature_id", "feature", *[f"{a}_{m}" for a in ANNOTATORS for m in ("exact_agreement", "cohens_kappa", "n")], "chosen"],
              [[fid, name, *[scores[fid][a][m] for a in ANNOTATORS for m in ("exact", "kappa", "n")], choice[fid]]
               for fid, name in FEATURES.items()])
    print("written", args.output, "and", args.results)


if __name__ == "__main__":
    main()
