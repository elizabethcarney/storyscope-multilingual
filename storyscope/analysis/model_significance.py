#!/usr/bin/env python3
"""
Paired permutation tests for differences between the story models, GPT and Claude.

The unit is the writing prompt: each model's value is its average over that prompt's English,
Mandarin and Kannada stories (or its category shares, for categorical features). Under the null
hypothesis the GPT and Claude labels are exchangeable within a prompt, so they are swapped at
random, prompt by prompt. P-values are Holm-corrected over the eight features. Per-language gaps
are reported alongside to show whether a difference points the same way in every language.

Prompts removed by the annotator's prompt-level filter are left out, per feature. With --per-language the
models are instead compared within each language separately (24 tests, Holm-corrected together).

Usage:
    python -m storyscope.analysis.model_significance                    # per-feature chosen annotator
    python -m storyscope.analysis.model_significance --per-language     # within each language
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


def setup(annotator: str, all_stories: bool) -> tuple:
    taxonomy, ids = load_taxonomy(), load_ids()
    choice = load_choice() if annotator == "best" else {fid: annotator for fid in FEATURES}
    labels = {a: load_labels(a) for a in set(choice.values())}
    dropped = {a: {} if all_stories else load_dropped(a) for a in set(choice.values())}
    return taxonomy, ids, choice, labels, dropped


def feature_array(fid: str, allowed: list, ids: list, labels: dict, dropped: set) -> np.ndarray:
    """Array of shape prompts x models x languages x dims. A prompt counts only if all six stories have a value."""
    rows = []
    for pid in ids:
        if pid in dropped:
            continue
        idx = [[value_index(allowed, labels.get((lang, s, pid), {}).get(fid, {}).get("value"))
                for lang in LANGUAGES] for s in SOURCES]
        if any(v is None for per_model in idx for v in per_model):
            continue
        rows.append([[[v + 1] if fid in ORDERED else np.eye(len(allowed))[v] for v in per_model]
                     for per_model in idx])
    return np.array(rows, dtype=float)


def shown_category(fid: str, allowed: list, gpt: np.ndarray, claude: np.ndarray) -> tuple:
    """(column, label) of the number reported: the score, or the category on which the models differ most."""
    if fid in ORDERED:
        return 0, "mean score"
    j = int(np.argmax(np.abs(gpt.mean(0) - claude.mean(0))))
    return j, f"share {allowed[j]}"


def run(annotator: str = "best", all_stories: bool = False) -> list:
    """One dict per feature: prompts used, GPT and Claude summaries, per-language summaries, p and Holm p."""
    taxonomy, ids, choice, labels, dropped = setup(annotator, all_stories)

    rng = np.random.default_rng(0)
    results = []
    for fid, name in FEATURES.items():
        allowed = [str(v) for v in taxonomy[fid]["values"]]
        a = choice[fid]
        x = feature_array(fid, allowed, ids, labels[a], dropped[a].get(fid, set()))
        rows = x
        gpt, claude = x[:, 0].mean(1), x[:, 1].mean(1)  # average over languages
        p = permutation_p(gpt - claude, fid in ORDERED, rng)

        j, measure = shown_category(fid, allowed, gpt, claude)
        scale = 1 if fid in ORDERED else 100
        by_language = {lang: (scale * x[:, 0, i, j].mean(), scale * x[:, 1, i, j].mean())
                       for i, lang in enumerate(LANGUAGES)}
        results.append({"feature": name, "annotator": a, "prompts": len(rows), "measure": measure,
                        "gpt": scale * gpt[:, j].mean(), "claude": scale * claude[:, j].mean(),
                        "by_language": by_language, "p": p})
    for r, adjusted in zip(results, holm([r["p"] for r in results])):
        r["p_holm"] = adjusted
    return results


def run_per_language(annotator: str = "best", all_stories: bool = False) -> list:
    """One dict per feature and language: GPT and Claude summaries, p, and Holm p over all feature x language tests."""
    taxonomy, ids, choice, labels, dropped = setup(annotator, all_stories)

    rng = np.random.default_rng(0)
    results = []
    for fid, name in FEATURES.items():
        allowed = [str(v) for v in taxonomy[fid]["values"]]
        a = choice[fid]
        x = feature_array(fid, allowed, ids, labels[a], dropped[a].get(fid, set()))
        j, measure = shown_category(fid, allowed, x[:, 0].mean(1), x[:, 1].mean(1))  # same category in every language
        scale = 1 if fid in ORDERED else 100
        for i, lang in enumerate(LANGUAGES):
            gpt, claude = x[:, 0, i], x[:, 1, i]
            results.append({"feature": name, "language": lang, "annotator": a, "prompts": len(x), "measure": measure,
                            "gpt": scale * gpt[:, j].mean(), "claude": scale * claude[:, j].mean(),
                            "p": permutation_p(gpt - claude, fid in ORDERED, rng)})
    for r, adjusted in zip(results, holm([r["p"] for r in results])):
        r["p_holm"] = adjusted
    return results


def main_per_language(args):
    results = run_per_language(args.annotator, args.all_stories)
    print(f"{'feature':28s}{'language':10s}{'prompts':>8s}{'GPT':>8s}{'Claude':>8s}{'p (Holm)':>10s}")
    for r in results:
        print(f"{r['feature']:28s}{r['language']:10s}{r['prompts']:>8d}{r['gpt']:8.2f}{r['claude']:8.2f}"
              f"{r['p_holm']:10.4f}{' *' if r['p_holm'] < 0.05 else ''}")
    output = args.output or (f"{RESULTS_DIR}/model_significance_per_language_{args.annotator}"
                             f"{'_all_stories' if args.all_stories else ''}.csv")
    write_csv(output, ["feature", "language", "annotator", "prompts", "measure", "gpt", "claude", "p", "p_holm", "significant"],
              [[r["feature"], r["language"], r["annotator"], r["prompts"], r["measure"], f"{r['gpt']:.4f}",
                f"{r['claude']:.4f}", f"{r['p']:.6f}", f"{r['p_holm']:.6f}", "yes" if r["p_holm"] < 0.05 else "no"]
               for r in results])
    print("written", output)


def main():
    parser = argparse.ArgumentParser(description="Test for feature differences between GPT and Claude stories")
    parser.add_argument("--annotator", choices=["best", *ANNOTATORS], default="best")
    parser.add_argument("--all-stories", action="store_true", help="Do not apply the prompt-level filter")
    parser.add_argument("--per-language", action="store_true", help="Compare the models within each language instead of averaging")
    parser.add_argument("--output", default=None, help="CSV path (default: in outputs/results/, named after the options)")
    args = parser.parse_args()
    if args.per_language:
        return main_per_language(args)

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
