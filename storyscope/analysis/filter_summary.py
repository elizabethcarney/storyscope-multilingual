#!/usr/bin/env python3
"""
Summarise the prompt-level filter: how many prompts it removes, and how repeatable it is.

prompt_filter.csv       per feature and annotator: prompts the filter drops and keeps, and which
                        annotator is chosen for the feature
prompt_filter_stability.csv
                        agreement between two independent groups of k samples (k = 1, 3, 5) on
                        whether the prompt fixes the feature; needs a votes file with at least 10
                        samples per prompt (the GPT-5.4-mini one)

Usage:
    python -m storyscope.analysis.filter_summary
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from storyscope.analysis.common import ANNOTATORS, FEATURES, RESULTS_DIR, load_choice, load_dropped, load_ids, write_csv

STABILITY_VOTES = "data/prompt_level_votes_english.json"
SAMPLES = 10


def majority(votes: list) -> bool | None:
    """True if a strict majority of the samples require a value; a tie counts as 'open'."""
    votes = [v for v in votes if v is not None]
    return None if not votes else sum(votes) * 2 > len(votes)


def stability(votes: dict, ids: list) -> list:
    """Rows [k, overall agreement, per-feature agreement...] between disjoint groups of k samples."""
    fixed = {(pid, i): ({f: bool(r[f]) for f in FEATURES} if (r := votes.get(f"{pid}|{i}")) is not None else None)
             for pid in ids for i in range(SAMPLES)}
    rows = []
    for k in (1, 3, 5):
        rng = random.Random(0)
        agree, total = Counter(), Counter()
        for _ in range(30 if k < 5 else 1):  # k = 5 has only one way to split 10 samples in two groups
            order = list(range(SAMPLES))
            rng.shuffle(order)
            groups = order[:k], order[k:2 * k]
            for pid in ids:
                for f in FEATURES:
                    x, y = (majority([fixed[pid, i][f] if fixed[pid, i] else None for i in g]) for g in groups)
                    if x is None or y is None:
                        continue
                    total[f] += 1
                    agree[f] += x == y
        rows.append([k, f"{sum(agree.values()) / sum(total.values()):.4f}", *[f"{agree[f] / total[f]:.4f}" for f in FEATURES]])
    return rows


def main():
    parser = argparse.ArgumentParser(description="Summarise the prompt-level filter")
    parser.add_argument("--votes", default=STABILITY_VOTES, help="Votes file with 10 samples per prompt")
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    args = parser.parse_args()

    ids = load_ids()
    choice = load_choice()
    dropped = {a: load_dropped(a) for a in ANNOTATORS}
    write_csv(f"{args.output_dir}/prompt_filter.csv",
              ["feature_id", "feature", "prompts", *[f"{a}_{m}" for a in ANNOTATORS for m in ("dropped", "kept")],
               "chosen_annotator", "chosen_kept"],
              [[fid, name, len(ids), *[v for a in ANNOTATORS for v in (len(dropped[a][fid]), len(ids) - len(dropped[a][fid]))],
                choice[fid], len(ids) - len(dropped[choice[fid]][fid])] for fid, name in FEATURES.items()])
    print(f"{'feature':30s}" + "".join(f"{a + ' kept':>14s}" for a in ANNOTATORS) + "  chosen")
    for fid, name in FEATURES.items():
        print(f"{name:30s}" + "".join(f"{len(ids) - len(dropped[a][fid]):>14d}" for a in ANNOTATORS) + f"  {choice[fid]}")

    rows = stability(json.load(open(args.votes)), ids)
    write_csv(f"{args.output_dir}/prompt_filter_stability.csv", ["samples_per_group", "overall", *FEATURES], rows)
    print("\nrepeatability of the 'prompt fixes this feature' decision between two independent groups of k samples:")
    for row in rows:
        print(f"  k={row[0]}: {100 * float(row[1]):.0f}%")


if __name__ == "__main__":
    main()
