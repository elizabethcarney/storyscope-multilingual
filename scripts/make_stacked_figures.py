"""Stacked 100% bar charts of feature values: one 16:9 slide per feature.

Columns are languages plus the human English originals. Left panel: all stories; right panel:
prompt-driven stories left out. Every column is counted on the same prompts (matched by prompt_id,
feature by feature), and the right panel drops a prompt if ANY story in the figure is flagged
prompt_driven for that feature. The aggregate figures pool GPT and Claude stories within a language.

Options: --annotator mini reads the *_mini feature folders (gpt-5.4-mini annotations); --ids FILE keeps only the prompt IDs
listed under "all" in that JSON; --no-human drops the human column (needed for mini, whose human annotations don't exist).

Run from the repository root:
    python scripts/make_stacked_figures.py claude outputs/figures/prompt_driven_stacked_claude
    python scripts/make_stacked_figures.py aggregate outputs/figures/prompt_driven_stacked_aggregate
    python scripts/make_stacked_figures.py gpt outputs/figures/prompt_driven_stacked
"""
import glob, json, re, sys, textwrap
from pathlib import Path

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def build_modes(suffix="", human=True, human_dir="outputs/features_english_human/human"):
    def flagged_dir(language, source):
        stem = "reasoning" if suffix == "_haiku" else "reasoning_promptflag"  # haiku has no per-story flags; use with --drop-file
        return f"outputs/features_{language}_{stem}{suffix}/{source}"
    gpt = {lang: flagged_dir(lang.lower(), "gpt") for lang in ("English", "Kannada", "Mandarin")}
    claude = {lang: flagged_dir(lang.lower(), "claude") for lang in ("English", "Kannada", "Mandarin")}
    hum = {"Human": [human_dir]} if human else {}
    tail = " + human English originals" if human else ""
    annotator = {"_mini": "gpt-5.4-mini", "_haiku": "claude-haiku-5-5"}.get(suffix)
    note = f"; model columns annotated with {annotator}" if annotator else ""
    note += "; human column: original StoryScope annotations" if annotator and human else ""
    return {
        "gpt": ({**{l: [d] for l, d in gpt.items()}, **hum}, "GPT-written stories" + tail + note),
        "claude": ({**{l: [d] for l, d in claude.items()}, **hum}, "Claude-written stories" + tail + note),
        "aggregate": ({l: [gpt[l], claude[l]] for l in gpt} | hum, "GPT + Claude stories pooled" + tail + note),
    }


MODES = build_modes()
TICKS = {"Human": "Human\n(English)"}
CAT = ["#2f6fdb", "#e0832a", "#2a9d6f", "#7a4fc4", "#c94f7c", "#8a8a8a", "#b8a21f", "#3aa6b9"]
SEQ = ["#dbe7fb", "#a9c4f2", "#6f9be6", "#3b6fcf", "#1f4496"]
WARN = "#b45309"


def load_taxonomy():
    tax = json.load(open("data/taxonomy.json"))["feature_taxonomy"]
    return {f["id"]: f for dim in tax.values()
            for aspect in dim.get("aspects", {}).values() for f in aspect["features"]}


def to_allowed(feature, v):
    allowed = [str(a) for a in feature["values"]]
    if str(v) in allowed:
        return str(v)
    m = re.match(r"\d+", str(v))
    return next((a for a in allowed
                 if m and re.match(r"\d+", a) and re.match(r"\d+", a).group() == m.group()), None)


def load_run(directory, feats, keep_ids=None):
    """{feature_id: {prompt_id: (value, prompt_driven)}} for one folder of flagged feature files."""
    files = sorted(glob.glob(f"{directory}/*.features.json"))
    if not files:
        raise SystemExit(f"No feature files in {directory}")
    data = {}
    for path in files:
        doc = json.load(open(path))
        for fid, entry in doc["features"].items():
            if fid not in feats:
                continue
            if keep_ids is not None and int(doc["prompt_id"]) not in keep_ids:
                continue
            value = to_allowed(feats[fid], entry["value"])
            if value is not None:  # skips e.g. "n/a"
                data.setdefault(fid, {})[int(doc["prompt_id"])] = (value, bool(entry.get("prompt_driven")))
    return data


def label(v):
    m = re.match(r"^(\d+)\s*[-_]\s*(.*)$", str(v))
    t = (m.group(2) if m else str(v)).replace("_", " ")
    return (m.group(1) + " · " if m else "") + (t if m else t[:1].upper() + t[1:])


def plot(feature, columns, footnote, out_file, dropped=None):
    """columns: {column name: [ {prompt_id: (value, driven)}, ... ]}"""
    runs = [r for col in columns.values() for r in col]
    common = set.intersection(*(set(r) for r in runs))
    if dropped is None:
        flagged = {pid for pid in common if any(r[pid][1] for r in runs)}
    else:  # prompt-level filter: the prompt itself fixes this feature, so drop it for every column
        flagged = {pid for pid in common if pid in dropped.get(feature['id'], set())}
    values = [str(v) for v in feature["values"]]
    ordered = feature["type"] in ("scale", "ordinal")
    pal = SEQ if ordered and len(values) <= 5 else CAT
    if ordered and len(values) > 5:
        pal = [plt.cm.Blues(0.2 + 0.7 * i / (len(values) - 1)) for i in range(len(values))]
    pooled = any(len(col) > 1 for col in columns.values())

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), dpi=200, sharey=True)
    fig.suptitle(feature["name"], fontsize=24, fontweight="bold", x=0.05, ha="left", y=0.965)
    fig.text(0.05, 0.895, textwrap.fill(feature["question"], 150), fontsize=11, color="#555", va="bottom")
    panels = (("All stories", common), ("Prompt-driven stories left out", common - flagged))
    for ax, (title, ids) in zip(axes, panels):
        excl = ax is axes[1]
        for ci, col in enumerate(columns.values()):
            vals = [run[pid][0] for run in col for pid in ids]
            bottom = 0
            for vi, v in enumerate(values):
                p = 100 * vals.count(v) / len(vals) if vals else 0
                color = pal[vi % len(pal)]
                ax.bar(ci, p, 0.7, bottom=bottom, color=color, edgecolor="white", linewidth=0.8)
                if p >= 6:
                    rgb = matplotlib.colors.to_rgb(color)
                    dark = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) < 0.6
                    ax.text(ci, bottom + p / 2, f"{p:.0f}%", ha="center", va="center", fontsize=9,
                            color="white" if dark else "#222")
                bottom += p
        ax.axvline(len(columns) - 1.5, color="#666", ls=(0, (5, 4)), lw=1.3, zorder=0)
        ax.set_xticks(range(len(columns)))
        names = [TICKS.get(c, c) for c in columns]
        ax.set_xticklabels(names, fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_ylabel("" if excl else "% of stories", fontsize=11)
        n = len(ids)
        unit = "prompts" if pooled else "stories per column"
        sub = f"n = {n} {unit}" + (f" ({len(flagged)} left out)" if excl else "")
        if pooled:
            sub += f"; pooled columns: {2 * n} stories"
        color = "black"
        if excl and n == 0:
            ax.text(0.5, 0.5, "No stories remain", transform=ax.transAxes, ha="center", fontsize=16, color=WARN)
        elif excl and n < 15:
            sub += f"\nOnly {n} remain: read as rough"
            color = WARN
        ax.set_title(f"{title}\n{sub}", fontsize=13, loc="left", pad=10, color=color)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [Patch(color=pal[i % len(pal)], label="\n".join(textwrap.wrap(label(v), 24)))
               for i, v in enumerate(values)]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(values), 5), frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.97, 0.17, textwrap.fill(footnote, 150), ha="right", fontsize=9, color="#777", va="bottom")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.27, wspace=0.08)
    fig.savefig(out_file)
    plt.close(fig)
    return len(common), len(common - flagged)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(MODES))
    ap.add_argument("out_dir")
    ap.add_argument("--annotator", choices=["full", "mini", "haiku"], default="full")
    ap.add_argument("--ids", default=None, help="JSON file whose 'all' list restricts the prompt IDs")
    ap.add_argument("--no-human", action="store_true")
    ap.add_argument("--drop-file", default=None, help="prompt-level filter JSON (scripts/prompt_level_filter.py); replaces the per-story prompt flags")
    ap.add_argument("--human-dir", default="outputs/features_english_human/human")
    a = ap.parse_args()
    mode, out = a.mode, Path(a.out_dir)
    columns, footnote = build_modes("" if a.annotator == "full" else f"_{a.annotator}", human=not a.no_human, human_dir=a.human_dir)[mode]
    keep = set(json.load(open(a.ids))["all"]) if a.ids else None
    dropped = {f: set(v) for f, v in json.load(open(a.drop_file))["dropped"].items()} if a.drop_file else None
    if dropped is not None:
        footnote += "; prompts the writing prompt determines are left out (prompt-level, 5-vote)"
    feats = load_taxonomy()
    data = {d: load_run(d, feats, keep) for dirs in columns.values() for d in dirs}
    out.mkdir(parents=True, exist_ok=True)
    for fid in feats:
        if not all(fid in run for run in data.values()):
            continue
        cols = {c: [data[d][fid] for d in dirs] for c, dirs in columns.items()}
        n_all, n_kept = plot(feats[fid], cols, footnote, out / f"{mode}_{fid}.png", dropped)
        print(f"{fid}: all={n_all} kept={n_kept}")


if __name__ == "__main__":
    main()
