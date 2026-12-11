#!/usr/bin/env python3
"""
Prompt-level filter: which features does a writing prompt itself determine?

The model sees only the (English) writing prompt and the feature definitions, never a story or
an assigned value, and says which allowed value(s) of each feature the prompt requires. It is
asked several times per prompt, and a prompt is dropped for a feature when a strict majority of
the samples require a value. Stories in every language are then left out for that feature.

Usage:
    # 1. sample (calls the model; overwrites --out)
    python -m storyscope.feature_application.prompt_level_filter sample \
        --ids data/selected_ids_100.json --samples 5 \
        --config config/models_haiku.yaml --out data/prompt_level_votes_english_haiku.json
    # 2. majority vote (no model calls)
    python -m storyscope.feature_application.prompt_level_filter decide \
        --votes data/prompt_level_votes_english_haiku.json --votes-used 5 \
        --out data/prompt_level_filter_5vote_haiku.json

Votes file format: {"<prompt_id>|<sample>": {"<feature_id>": [required values]}, ...}
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from storyscope.feature_application.apply_features import Taxonomy, _best_match, generate_dimension_json
from storyscope.providers import get_provider, load_config

logger = logging.getLogger(__name__)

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

def load_prompts(stories_dir: str) -> dict:
    """{prompt_id: writing prompt} from the metadata.json files of a story folder."""
    prompts = {}
    for meta_path in Path(stories_dir).glob("*/metadata.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("prompt") and meta.get("prompt_id") is not None:
            prompts[int(meta["prompt_id"])] = meta["prompt"]
    return prompts


def build_prompt(features: list, writing_prompt: str) -> str:
    block = "\n\n".join(
        f"**{f.id}** ({f.name}) [{f.type}]: {f.question}\n  Allowed values: {', '.join(str(v) for v in f.values)}"
        for f in features)
    return PROMPT.format(writing_prompt=writing_prompt, features=block)


def ask(provider, features: list, writing_prompt: str, attempts: int = 4) -> dict | None:
    """{feature_id: required values} for one sample, or None if no complete answer after `attempts` tries."""
    for _ in range(attempts):
        try:
            answer = generate_dimension_json(provider, build_prompt(features, writing_prompt), "prompt_level")
        except Exception as e:
            logger.warning(f"Model call failed: {e}")
            continue
        if all(isinstance(answer.get(f.id), dict) and isinstance(answer[f.id].get("required_values"), list)
               for f in features):
            required = {}
            for f in features:
                allowed = [str(v) for v in f.values]
                matched = (_best_match(str(v), allowed) for v in answer[f.id]["required_values"])
                required[f.id] = sorted({m for m in matched if m in allowed})
            return required
    return None


def sample(args):
    taxonomy = Taxonomy.from_json(args.taxonomy)
    by_id = {f.id: f for d in taxonomy.dimensions for f in d.features}
    features = [by_id[i] for i in FEATURES]
    provider = get_provider(load_config(args.config), stage="feature_application")
    ids = json.load(open(args.ids))["all"]
    prompts = load_prompts(args.stories_dir)
    missing = [i for i in ids if i not in prompts]
    if missing:
        raise SystemExit(f"No writing prompt in {args.stories_dir} for IDs {missing[:5]}")

    def one(job):
        pid, k = job
        return f"{pid}|{k}", ask(provider, features, prompts[pid])

    jobs = [(pid, k) for pid in ids for k in range(args.samples)]
    with ThreadPoolExecutor(args.parallel) as ex:
        results = dict(ex.map(one, jobs))
    json.dump(results, open(args.out, "w"), ensure_ascii=False)
    logger.info(f"{len(jobs)} samples, {sum(v is None for v in results.values())} failed; written {args.out}")


def decide(args):
    votes = json.load(open(args.votes))
    per = defaultdict(lambda: defaultdict(list))
    for key, required in votes.items():
        pid, k = key.split("|")
        if required is not None and int(k) < args.votes_used:
            for f in FEATURES:
                per[int(pid)][f].append(bool(required[f]))
    out = {"method": f"prompt-level, strict majority of the first {args.votes_used} samples require a value",
           "votes_used": args.votes_used,
           "dropped": {f: sorted(p for p in per if sum(per[p][f]) * 2 > len(per[p][f])) for f in FEATURES},
           "fixed_votes": {str(p): {f: f"{sum(per[p][f])}/{len(per[p][f])}" for f in FEATURES} for p in sorted(per)}}
    json.dump(out, open(args.out, "w"), indent=1)
    print({f: f"{len(v)} dropped" for f, v in out["dropped"].items()})


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Find features that the writing prompt itself determines")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="Ask the model about each writing prompt several times")
    s.add_argument("--ids", required=True, help="JSON file whose 'all' list gives the prompt IDs")
    s.add_argument("--stories-dir", default="data/stories_english", help="Where the English writing prompts are read from")
    s.add_argument("--taxonomy", default="data/taxonomy.json")
    s.add_argument("--config", required=True, help="Model config; the feature_application model is used")
    s.add_argument("--samples", type=int, default=5)
    s.add_argument("--parallel", type=int, default=24)
    s.add_argument("--out", required=True)
    d = sub.add_parser("decide", help="Majority vote over saved samples")
    d.add_argument("--votes", required=True)
    d.add_argument("--votes-used", type=int, default=5)
    d.add_argument("--out", required=True)
    args = parser.parse_args()
    {"sample": sample, "decide": decide}[args.command](args)


if __name__ == "__main__":
    main()
