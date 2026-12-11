"""Prompt-level filter: which features does a writing prompt itself determine?

The model sees only the (English) writing prompt and the feature definitions, never a story, and says which allowed value(s)
of each feature the prompt requires. A prompt is dropped for a feature when a strict majority of the first --votes samples
require a value. Stories from every language are then excluded for that feature.

  sample + decide:  python scripts/prompt_level_filter.py sample --ids data/selected_ids_100.json --samples 5 --out data/prompt_level_votes_english.json
  decide from votes: python scripts/prompt_level_filter.py decide --votes data/prompt_level_votes_english.json --votes-used 5 --out data/prompt_level_filter_5vote.json
Votes file format: {"<prompt_id>|<sample>": {"<feature_id>": [required values]}, ...}
"""
import argparse, glob, json, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

FEATURES = "AGENT_EMO_009 PER_DIA_001 PLT_MOR_002 PLT_STR_003 SET_LOC_011 SIT_MET_002 STY_ALL_017 TMP_ORD_010".split()

PROMPT = """You are checking which aspects of a story are already settled by the writing prompt it will be written from.

# WRITING PROMPT

<writing_prompt>
{writing_prompt}
</writing_prompt>

# FEATURES

{features}

# TASK

The writing prompt may be in any language; judge its meaning, not its wording. No story is shown: decide from the writing prompt and the feature definitions alone.

For each feature, decide which of its allowed values the writing prompt requires, meaning that anyone following the prompt faithfully would end up with that value whatever other creative choices they made. A prompt requires a value only if it states it or unambiguously entails it. If the prompt is silent, only hints, makes a value likelier, or leaves the choice to the writer, nothing is required. Describing a character, a situation, a theme or a mood is not the same as fixing how the story treats it or how it is told.

Return a single JSON object with every feature ID above as a key. Each value must be an object with three keys, in this order:
- "prompt_reasoning": a brief explanation (in English) pointing to the part of the prompt that fixes the requirement, or saying that the prompt leaves the feature open
- "required_values": a list of the allowed value(s) the prompt requires, exactly as written above; an empty list when nothing is required
- "prompt_basis": the exact words of the writing prompt that fix the requirement, copied verbatim in the prompt's own language; an empty string when nothing is required
"""

def sample(args):
    from storyscope.providers import load_config, get_provider
    from storyscope.feature_application.apply_features import Taxonomy, _best_match
    from storyscope.feature_application.flag_prompt_driven import generate_dimension_json
    tax = Taxonomy.from_json("data/taxonomy.json"); TF = {f.id: f for d in tax.dimensions for f in d.features}
    provider = get_provider(load_config(args.config), stage="feature_application")
    ids = json.load(open(args.ids))["all"]
    wp = {int(json.load(open(m))["prompt_id"]): json.load(open(m))["prompt"] for m in glob.glob("data/stories_english/*/metadata.json")}
    block = "\n\n".join(f"**{TF[i].id}** ({TF[i].name}) [{TF[i].type}]: {TF[i].question}\n  Allowed values: {', '.join(str(v) for v in TF[i].values)}" for i in FEATURES)
    def one(job):
        pid, k = job
        for _ in range(4):
            try: a = generate_dimension_json(provider, PROMPT.format(writing_prompt=wp[pid], features=block), "prompt_level")
            except Exception: continue
            if all(isinstance(a.get(i), dict) and isinstance(a[i].get("required_values"), list) for i in FEATURES):
                return f"{pid}|{k}", {i: sorted({r for r in (_best_match(str(v), [str(x) for x in TF[i].values]) for v in a[i]["required_values"]) if r in [str(x) for x in TF[i].values]}) for i in FEATURES}
        return f"{pid}|{k}", None
    with ThreadPoolExecutor(24) as ex: res = dict(ex.map(one, [(p, k) for p in ids for k in range(args.samples)]))
    json.dump(res, open(args.out, "w"), ensure_ascii=False)

def decide(args):
    votes = json.load(open(args.votes)); per = defaultdict(lambda: defaultdict(list))
    for key, r in votes.items():
        pid, k = key.split("|")
        if r is not None and int(k) < args.votes_used:
            for f in FEATURES: per[int(pid)][f].append(bool(r[f]))
    out = {"method": f"prompt-level, strict majority of the first {args.votes_used} samples require a value", "votes_used": args.votes_used,
           "dropped": {f: sorted(p for p in per if sum(per[p][f]) * 2 > len(per[p][f])) for f in FEATURES},
           "fixed_votes": {str(p): {f: f"{sum(per[p][f])}/{len(per[p][f])}" for f in FEATURES} for p in sorted(per)}}
    json.dump(out, open(args.out, "w"), indent=1)
    print({f: f"{len(v)} dropped" for f, v in out["dropped"].items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--ids", required=True); s.add_argument("--samples", type=int, default=5); s.add_argument("--out", required=True); s.add_argument("--config", default="config/models_mini.yaml")
    d = sub.add_parser("decide"); d.add_argument("--votes", required=True); d.add_argument("--votes-used", type=int, default=5); d.add_argument("--out", required=True)
    a = ap.parse_args(); {"sample": sample, "decide": decide}[a.cmd](a)
