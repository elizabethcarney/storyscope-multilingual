#!/usr/bin/env python3
"""
Paired permutation tests for differences between languages.

The unit is the writing prompt; each language has that prompt's GPT and Claude story. For each
pair of languages the null hypothesis is that the language labels are exchangeable within a
prompt, so they are swapped at random, prompt by prompt. The statistic is the difference in mean
score (ordered features) or the total variation distance between the category shares
(categorical features). P-values are Holm-corrected over all feature x language-pair tests.

Prompts removed by the annotator's prompt-level filter are left out, per feature. Results are printed
and saved to outputs/results/language_significance_<annotator>[_all_stories].csv.

Usage:
    python -m storyscope.analysis.language_significance                    # per-feature chosen annotator
    python -m storyscope.analysis.language_significance --annotator mini   # one annotator for everything
    python -m storyscope.analysis.language_significance --all-stories      # without the prompt filter
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

from storyscope.analysis.common import (
    ANNOTATORS, FEATURES, LANGUAGES, ORDERED, RESULTS_DIR, SOURCES,
    load_choice, load_dropped, load_ids, load_labels, load_taxonomy, value_index, write_csv,
)

N_PERM = 100_000
BATCH = 10_000


def feature_values(fid: str, allowed: list, ids: list, labels: dict, dropped: set) -> tuple:
    """({language: one row per prompt}, prompts used). A prompt counts only if all six stories have a value."""
    vals, kept = {lang: [] for lang in LANGUAGES}, 0
    for pid in ids:
        if pid in dropped:
            continue
        idx = {(lang, s): value_index(allowed, labels[(lang, s, pid)].get(fid, {}).get("value"))
               if (lang, s, pid) in labels else None
               for lang in LANGUAGES for s in SOURCES}
        if any(v is None for v in idx.values()):
            continue
        kept += 1
        for lang in LANGUAGES:
            two = [idx[(lang, s)] for s in SOURCES]
            # ordered: mean score of the two stories; categorical: share of each category among the two
            vals[lang].append([np.mean(two) + 1] if fid in ORDERED else np.bincount(two, minlength=len(allowed)) / 2)
    return vals, kept


def permutation_p(diff: np.ndarray, ordered: bool, rng) -> float:
    """P-value for paired per-prompt differences (prompts x dimensions) under random swaps."""
    def stat(m):
        return np.abs(m).sum(-1) * (1 if ordered else 0.5)

    observed = stat(diff.mean(0))
    extreme = 0
    for _ in range(N_PERM // BATCH):
        signs = rng.choice([-1.0, 1.0], size=(BATCH, len(diff)))
        # einsum rather than @, which raises spurious floating-point warnings on some builds
        extreme += int((stat(np.einsum("ij,jk->ik", signs, diff) / len(diff)) >= observed - 1e-12).sum())
    return (extreme + 1) / (N_PERM + 1)


def holm(pvalues: list) -> list:
    """Holm step-down correction, returned in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        adjusted[i] = running
    return adjusted


def run(annotator: str = "best", all_stories: bool = False) -> list:
    """Rows of [feature name, language pair, prompts, effect, p, Holm-corrected p]."""
    taxonomy = load_taxonomy()
    ids = load_ids()
    choice = load_choice() if annotator == "best" else {fid: annotator for fid in FEATURES}
    labels = {a: load_labels(a) for a in set(choice.values())}
    dropped = {a: {} if all_stories else load_dropped(a) for a in set(choice.values())}

    rng = np.random.default_rng(0)
    rows = []
    for fid, name in FEATURES.items():
        allowed = [str(v) for v in taxonomy[fid]["values"]]
        a = choice[fid]
        vals, kept = feature_values(fid, allowed, ids, labels[a], dropped[a].get(fid, set()))
        for first, second in itertools.combinations(LANGUAGES, 2):
            x, y = np.array(vals[first]), np.array(vals[second])
            p = permutation_p(x - y, fid in ORDERED, rng)
            if fid in ORDERED:
                effect = f"{x.mean():.2f} vs {y.mean():.2f}"
            else:
                mx, my = x.mean(0), y.mean(0)
                j = int(np.argmax(np.abs(mx - my)))
                effect = f"{allowed[j].split('_')[0]}: {100 * mx[j]:.0f}% vs {100 * my[j]:.0f}%"
            rows.append([name, f"{first[:3]} vs {second[:3]}", kept, effect, p])
    for row, adjusted in zip(rows, holm([r[4] for r in rows])):
        row.append(adjusted)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Test for feature differences between languages")
    parser.add_argument("--annotator", choices=["best", *ANNOTATORS], default="best",
                        help="'best' uses the per-feature choice from annotator_agreement")
    parser.add_argument("--all-stories", action="store_true", help="Do not apply the prompt-level filter")
    parser.add_argument("--output", default=None, help="CSV path (default: in outputs/results/, named after the options)")
    args = parser.parse_args()

    print(f"{'feature':28s}{'languages':12s}{'prompts':>8s}  {'values':34s}{'p':>9s}{'p (Holm)':>10s}")
    rows = run(args.annotator, args.all_stories)
    for name, pair, n, effect, p, adj in rows:
        print(f"{name:28s}{pair:12s}{n:>8d}  {effect:34s}{p:9.4f}{adj:10.4f}{'  *' if adj < 0.05 else ''}")

    output = args.output or f"{RESULTS_DIR}/language_significance_{args.annotator}{'_all_stories' if args.all_stories else ''}.csv"
    write_csv(output, ["feature", "languages", "prompts", "values", "p", "p_holm", "significant"],
              [[name, pair, n, effect, f"{p:.6f}", f"{adj:.6f}", "yes" if adj < 0.05 else "no"]
               for name, pair, n, effect, p, adj in rows])
    print("written", output)


if __name__ == "__main__":
    main()
