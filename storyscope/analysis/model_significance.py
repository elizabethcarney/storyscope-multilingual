#!/usr/bin/env python3
"""
Paired permutation tests for differences between the story models, GPT and Claude.

The unit is the writing prompt: each model's value is its average over that prompt's English,
Mandarin and Kannada stories (or its category shares, for categorical features). Under the null
hypothesis the GPT and Claude labels are exchangeable within a prompt, so they are swapped at
random, prompt by prompt. P-values are Holm-corrected over the eight features. Per-language gaps
are reported alongside to show whether a difference points the same way in every language.

Prompts removed by the annotator's prompt-level filter are left out, per feature.

Usage:
    python -m storyscope.analysis.model_significance                    # per-feature chosen annotator
    python -m storyscope.analysis.model_significance --annotator mini   # one annotator for everything
"""

from __future__ import annotations

import argparse

import numpy as np

from storyscope.analysis.common import (
    ANNOTATORS, FEATURES, LANGUAGES, ORDERED, RESULTS_DIR, SOURCES,
    load_choice, load_dropped, load_ids, load_labels, load_taxonomy, value_index, write_csv,
)
from storyscope.analysis.language_significance import holm, permutation_p


def run(annotator: str = "best", all_stories: bool = False) -> list:
    """One dict per feature: prompts used, GPT and Claude summaries, per-language summaries, p and Holm p."""
    taxonomy, ids = load_taxonomy(), load_ids()
    choice = load_choice() if annotator == "best" else {fid: annotator for fid in FEATURES}
    labels = {a: load_labels(a) for a in set(choice.values())}
    dropped = {a: {} if all_stories else load_dropped(a) for a in set(choice.values())}

    rng = np.random.default_rng(0)
    results = []
    for fid, name in FEATURES.items():
        allowed = [str(v) for v in taxonomy[fid]["values"]]
        a = choice[fid]
        rows = []  # prompts x models x languages x dims
        for pid in ids:
            if pid in dropped[a].get(fid, set()):
                continue
            idx = [[value_index(allowed, labels[a].get((lang, s, pid), {}).get(fid, {}).get("value"))
                    for lang in LANGUAGES] for s in SOURCES]
            if any(v is None for per_model in idx for v in per_model):
                continue
            rows.append([[[v + 1] if fid in ORDERED else np.eye(len(allowed))[v] for v in per_model]
                         for per_model in idx])
        x = np.array(rows, dtype=float)
        gpt, claude = x[:, 0].mean(1), x[:, 1].mean(1)  # average over languages
        p = permutation_p(gpt - claude, fid in ORDERED, rng)

        if fid in ORDERED:
            j, measure = 0, "mean score"
        else:  # show the category on which the two models differ most
            j = int(np.argmax(np.abs(gpt.mean(0) - claude.mean(0))))
            measure = f"share {allowed[j]}"
        scale = 1 if fid in ORDERED else 100
        by_language = {lang: (scale * x[:, 0, i, j].mean(), scale * x[:, 1, i, j].mean())
                       for i, lang in enumerate(LANGUAGES)}
        results.append({"feature": name, "annotator": a, "prompts": len(rows), "measure": measure,
                        "gpt": scale * gpt[:, j].mean(), "claude": scale * claude[:, j].mean(),
                        "by_language": by_language, "p": p})
    for r, adjusted in zip(results, holm([r["p"] for r in results])):
        r["p_holm"] = adjusted
    return results


def main():
    parser = argparse.ArgumentParser(description="Test for feature differences between GPT and Claude stories")
    parser.add_argument("--annotator", choices=["best", *ANNOTATORS], default="best")
    parser.add_argument("--all-stories", action="store_true", help="Do not apply the prompt-level filter")
    parser.add_argument("--output", default=None, help="CSV path (default: in outputs/results/, named after the options)")
    args = parser.parse_args()

    results = run(args.annotator, args.all_stories)
    print(f"{'feature':28s}{'prompts':>8s}{'GPT':>8s}{'Claude':>8s}{'p (Holm)':>10s}   GPT/Claude by language"
          f" ({', '.join(lang[:3] for lang in LANGUAGES)})")
    for r in results:
        langs = "  ".join(f"{g:.2f}/{c:.2f}" if r["measure"] == "mean score" else f"{g:.0f}/{c:.0f}%"
                          for g, c in r["by_language"].values())
        print(f"{r['feature']:28s}{r['prompts']:>8d}{r['gpt']:8.2f}{r['claude']:8.2f}{r['p_holm']:10.4f}"
              f"{' *' if r['p_holm'] < 0.05 else '  '} {langs}  [{r['measure']}]")

    output = args.output or f"{RESULTS_DIR}/model_significance_{args.annotator}{'_all_stories' if args.all_stories else ''}.csv"
    write_csv(output,
              ["feature", "annotator", "prompts", "measure", "gpt", "claude",
               *[f"{m}_{lang}" for lang in LANGUAGES for m in ("gpt", "claude")], "p", "p_holm", "significant"],
              [[r["feature"], r["annotator"], r["prompts"], r["measure"], f"{r['gpt']:.4f}", f"{r['claude']:.4f}",
                *[f"{v:.4f}" for pair in r["by_language"].values() for v in pair],
                f"{r['p']:.6f}", f"{r['p_holm']:.6f}", "yes" if r["p_holm"] < 0.05 else "no"] for r in results])
    print("written", output)


if __name__ == "__main__":
    main()
