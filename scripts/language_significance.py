"""Paired permutation tests for differences between languages (annotator's labels with its own prompt filter).

Unit = writing prompt; each language has that prompt's GPT and Claude story. For each pair of languages, the null
hypothesis is that the language labels are exchangeable within a prompt: swap them at random, prompt by prompt.
Statistic: difference in mean score (ordered features) or total variation distance between the category shares
(categorical features). P-values are Holm-corrected over all feature x language-pair tests.

Usage (repo root): python scripts/language_significance.py [--mini | --best] [--all-stories]   (default annotator: Haiku)
--best uses, per feature, the annotator that agrees more with the StoryScope labels (see MINI_BETTER).
"""
import glob, itertools, json, re, sys
import numpy as np

FEATURES = {"PER_DIA_001": "Dialogue proportion", "SET_LOC_011": "Location variety", "STY_ALL_017": "Allusion density",
            "TMP_ORD_010": "Chronological discontinuity", "PLT_STR_003": "Subplot density", "PLT_MOR_002": "Moral stance",
            "AGENT_EMO_009": "Emotion expression", "SIT_MET_002": "Direct address"}
ORDERED = {"PER_DIA_001", "SET_LOC_011", "STY_ALL_017", "TMP_ORD_010", "PLT_STR_003"}
LANGS = ("english", "kannada", "mandarin")
N_PERM = 100_000

tax = json.load(open("data/taxonomy.json"))["feature_taxonomy"]
ALLOWED = {f["id"]: [str(v) for v in f["values"]] for d in tax.values() for a in d["aspects"].values() for f in a["features"]}
ids = json.load(open("data/selected_ids_100.json"))["all"]
MINI_BETTER = {"SIT_MET_002", "SET_LOC_011", "STY_ALL_017"}  # higher exact agreement with StoryScope than Haiku (English)
FILTERS = {"mini": "data/prompt_level_filter_5vote.json", "haiku": "data/prompt_level_filter_5vote_haiku.json"}

def annotator(fid):
    if "--best" in sys.argv:
        return "mini" if fid in MINI_BETTER else "haiku"
    return "mini" if "--mini" in sys.argv else "haiku"

def index(fid, v):
    allowed = ALLOWED[fid]
    if str(v) in allowed:
        return allowed.index(str(v))
    m = re.match(r"\d+", str(v))
    return next((i for i, a in enumerate(allowed) if m and re.match(r"\d+", a) and re.match(r"\d+", a).group() == m.group()), None)

def load(name):
    out = {}  # (language, source, prompt_id) -> features
    for lang in LANGS:
        for src in ("gpt", "claude"):
            for path in glob.glob(f"outputs/features_{lang}_reasoning_{name}/{src}/*.features.json"):
                doc = json.load(open(path))
                out[(lang, src, int(doc["prompt_id"]))] = doc["features"]
    return out

LABELS = {name: load(name) for name in FILTERS}
DROPPED = {name: {} if "--all-stories" in sys.argv else json.load(open(path))["dropped"] for name, path in FILTERS.items()}

rng = np.random.default_rng(0)
rows = []
for fid, name in FEATURES.items():
    k = len(ALLOWED[fid])
    data, dropped = LABELS[annotator(fid)], DROPPED[annotator(fid)]
    vals, kept = {l: [] for l in LANGS}, 0
    for pid in ids:
        if pid in dropped.get(fid, []):
            continue
        idx = {(l, s): index(fid, data[(l, s, pid)].get(fid, {}).get("value")) if (l, s, pid) in data else None
               for l in LANGS for s in ("gpt", "claude")}
        if any(v is None for v in idx.values()):
            continue
        kept += 1
        for l in LANGS:
            two = [idx[(l, "gpt")], idx[(l, "claude")]]
            # ordered: mean score of the two stories; categorical: share of each category among the two
            vals[l].append([np.mean(two) + 1] if fid in ORDERED else np.bincount(two, minlength=k) / 2)
    for a, b in itertools.combinations(LANGS, 2):
        diff = np.array(vals[a]) - np.array(vals[b])           # prompts x dims
        stat = lambda m: np.abs(m).sum(-1) * (1 if fid in ORDERED else 0.5)
        observed = stat(diff.mean(0))
        extreme = 0
        for _ in range(N_PERM // 10_000):
            signs = rng.choice([-1.0, 1.0], size=(10_000, len(diff)))
            extreme += int((stat(np.einsum("ij,jk->ik", signs, diff) / len(diff)) >= observed - 1e-12).sum())
        if fid in ORDERED:
            effect = f"{np.mean(vals[a]):.2f} vs {np.mean(vals[b]):.2f}"
        else:
            ma, mb = np.mean(vals[a], 0), np.mean(vals[b], 0)
            j = int(np.argmax(np.abs(ma - mb)))
            effect = f"{ALLOWED[fid][j].split('_')[0]}: {100 * ma[j]:.0f}% vs {100 * mb[j]:.0f}%"
        rows.append([name, f"{a[:3]} vs {b[:3]}", kept, effect, (extreme + 1) / (N_PERM + 1)])

# Holm correction
order = sorted(range(len(rows)), key=lambda i: rows[i][4])
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, rows[i][4] * (len(rows) - rank)))
    rows[i].append(running)

print(f"{'feature':28s}{'languages':12s}{'prompts':>8s}  {'values':34s}{'p':>9s}{'p (Holm)':>10s}")
for name, pair, n, effect, p, adj in rows:
    print(f"{name:28s}{pair:12s}{n:>8d}  {effect:34s}{p:9.4f}{adj:10.4f}{'  *' if adj < 0.05 else ''}")
