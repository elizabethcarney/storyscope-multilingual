#!/usr/bin/env python3
"""
Post-hoc step: flag feature values that are a result of the writing prompt.

Takes the output of apply_features (ideally from a --reasoning run) and, for each
story, asks the model in a single call covering all of the story's features whether
each assigned value is mainly a direct consequence of something the writing prompt
explicitly specifies (for example an allusion to Brer Rabbit in a story whose prompt
asks for a Brer Rabbit tale). The model sees the writing prompt and, for every
feature, its definition (name, question, allowed values), the assigned value and the
earlier reasoning. It does not see the story, so this is cheap.

Each feature gets three extra fields: "prompt_driven" (bool), "prompt_basis"
(the prompt's own words behind the value, empty when false) and "prompt_reasoning"
(a short explanation of the decision). Input files are not
modified; results are written to --output-dir with the same relative layout.

Usage:
    python -m storyscope.feature_application.flag_prompt_driven \
        --features-dir outputs/features_english_reasoning \
        --stories-dir data/stories_english \
        --taxonomy data/taxonomy.json \
        --output-dir outputs/features_english_reasoning_promptflag \
        --config config/models.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

from storyscope.feature_application.apply_features import (
    Feature, Taxonomy, generate_dimension_json,
)
from storyscope.providers import get_provider, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_flag_prompt(items: list, writing_prompt: str) -> str:
    """Prompt asking, for all of a story's features at once, which values are a result of the writing prompt.

    items: list of (Feature, value, reasoning) for the story.
    """
    blocks = []
    for feature, value, reasoning in items:
        lines = [
            f"**{feature.id}** ({feature.name}) [{feature.type}]: {feature.question}",
            f"  Allowed values: {', '.join(str(v) for v in feature.values)}",
            f"  Assigned value: {json.dumps(value, ensure_ascii=False)}",
        ]
        if reasoning:
            lines.append(f"  Reasoning given for this value: {reasoning}")
        blocks.append("\n".join(lines))
    features_block = "\n\n".join(blocks)

    return f"""You are checking whether a story's feature values are a result of the writing prompt that the story was written from.

# WRITING PROMPT

<writing_prompt>
{writing_prompt}
</writing_prompt>

# FEATURES AND THE VALUES ASSIGNED TO THE STORY

{features_block}

# TASK

For each feature, decide whether the assigned value is mainly a direct consequence of something the writing prompt explicitly specifies or supplies, such as a named character, work or setting, a required point of view, form, structure or tone, or events the story must contain. For example, an allusion to Brer Rabbit is prompt-driven if the prompt asks for a Brer Rabbit tale.

Answer false when the value reflects choices the writer made beyond the prompt, or when the prompt merely makes it possible or likely without requiring it. Do not re-judge the values themselves; take them as given. Judge each feature separately.

Return a single JSON object with every feature ID above as a key. Each value must be an object with three keys, in this order:
- "prompt_reasoning": a brief explanation (in English) of why the value is or is not a result of the writing prompt, pointing to the specific part of the prompt where there is one
- "prompt_driven": true or false, consistent with your reasoning
- "prompt_basis": the exact words of the writing prompt that drive the value, copied verbatim in the prompt's own language; an empty string when "prompt_driven" is false
"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def basis_is_verbatim(basis: str, writing_prompt: str) -> bool:
    """True if every piece of the quoted basis (pieces may be joined by '...') appears in the prompt."""
    pieces = [_norm(p) for p in re.split(r"\.{3}|\u2026", basis)]
    return all(p in _norm(writing_prompt) for p in pieces if p)


def flag_story(provider, taxonomy_features: Dict[str, Feature], features: Dict[str, Any],
               writing_prompt: str, attempts: int = 3):
    """Flag all of one story's features in a single call. Returns (flagged_features, stats)."""
    items, ids = [], []
    for fid, entry in features.items():
        if fid not in taxonomy_features:
            logger.warning(f"  {fid} not in taxonomy; left unflagged")
            continue
        if isinstance(entry, dict) and "value" in entry:
            value, reasoning = entry["value"], entry.get("reasoning", "")
        else:
            value, reasoning = entry, ""
        items.append((taxonomy_features[fid], value, reasoning))
        ids.append(fid)

    prompt = build_flag_prompt(items, writing_prompt)
    answer, missing = {}, ids
    for attempt in range(1, attempts + 1):
        answer = generate_dimension_json(provider, prompt, "prompt_flag")
        missing = [i for i in ids if not isinstance(answer.get(i), dict)]
        if not missing:
            break
        logger.warning(f"  Missing features {missing} in answer; retrying ({attempt}/{attempts})")
    if missing:
        raise ValueError(f"model did not answer for {missing} after {attempts} attempts")

    flagged: Dict[str, Any] = {}
    stats = {"flagged": 0, "unverified_basis": 0}
    for fid, entry in features.items():
        if fid not in answer:
            flagged[fid] = entry
            continue
        driven = answer[fid].get("prompt_driven") is True
        basis = str(answer[fid].get("prompt_basis") or "") if driven else ""
        if basis and not basis_is_verbatim(basis, writing_prompt):
            stats["unverified_basis"] += 1
        base = entry if isinstance(entry, dict) and "value" in entry else {"value": entry}
        flagged[fid] = {
            **base,
            "prompt_driven": driven,
            "prompt_basis": basis,
            "prompt_reasoning": str(answer[fid].get("prompt_reasoning") or ""),
        }
        stats["flagged"] += int(driven)
    return flagged, stats


def load_prompts(stories_dir: Optional[str], csv: Optional[str]) -> Dict[int, str]:
    """Map prompt_id -> writing prompt from story metadata.json files or a CSV/parquet."""
    prompts: Dict[int, str] = {}
    if stories_dir:
        for meta_path in Path(stories_dir).glob("*/metadata.json"):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("prompt") and meta.get("prompt_id") is not None:
                prompts[int(meta["prompt_id"])] = meta["prompt"]
    if csv:
        import pandas as pd
        df = pd.read_parquet(csv) if csv.endswith(".parquet") else pd.read_csv(csv, low_memory=False)
        for pid, text in zip(df["prompt_id"], df["prompt"]):
            if isinstance(text, str) and text.strip():
                prompts.setdefault(int(pid), text)
    return prompts


def main():
    parser = argparse.ArgumentParser(description="Flag feature values that are a result of the writing prompt")
    parser.add_argument("--features-dir", required=True, help="Output directory of apply_features")
    parser.add_argument("--stories-dir", default=None,
                        help="Directory of <id>_<title>/metadata.json holding each story's writing prompt")
    parser.add_argument("--csv", default=None, help="CSV or parquet with prompt_id and prompt columns (alternative to --stories-dir)")
    parser.add_argument("--taxonomy", required=True, help="Path to taxonomy JSON")
    parser.add_argument("--output-dir", required=True, help="Where to write the flagged feature files")
    parser.add_argument("--config", default="config/models.yaml", help="Path to models.yaml")
    parser.add_argument("--provider", default=None, help="Override provider")
    parser.add_argument("--model", default=None, help="Override model")
    parser.add_argument("--parallel", type=int, default=4, help="Number of stories processed in parallel")
    parser.add_argument("--resume", action="store_true", help="Skip stories already in --output-dir")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of stories")
    args = parser.parse_args()

    if not args.stories_dir and not args.csv:
        parser.error("one of --stories-dir or --csv is required to find the writing prompts")
    features_dir, output_dir = Path(args.features_dir), Path(args.output_dir)
    if features_dir.resolve() == output_dir.resolve():
        parser.error("--output-dir must differ from --features-dir")

    taxonomy = Taxonomy.from_json(args.taxonomy)
    taxonomy_features = {f.id: f for d in taxonomy.dimensions for f in d.features}
    prompts = load_prompts(args.stories_dir, args.csv)
    logger.info(f"Taxonomy: {len(taxonomy_features)} features; writing prompts found: {len(prompts)}")

    config = load_config(args.config)
    provider = get_provider(config, stage="feature_application",
                            provider_name=args.provider, model=args.model)

    files = sorted(features_dir.rglob("*.features.json"))
    if args.limit:
        files = files[: args.limit]
    tasks, no_prompt = [], []
    for path in files:
        out_file = output_dir / path.relative_to(features_dir)
        if args.resume and out_file.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = data.get("prompt_id")
        if pid is None or int(pid) not in prompts:
            no_prompt.append(path.name)
            continue
        tasks.append((path, out_file, data, prompts[int(pid)]))
    if no_prompt:
        raise SystemExit(f"No writing prompt for {len(no_prompt)} feature files, e.g. {no_prompt[:3]}. "
                         "Check --stories-dir/--csv, or use --limit/--resume to narrow the run.")
    logger.info(f"Stories to process: {len(tasks)}")

    ok = failed = 0
    start = time.time()

    def worker(task):
        path, out_file, data, writing_prompt = task
        flagged, stats = flag_story(provider, taxonomy_features, data["features"], writing_prompt)
        data["features"] = flagged
        data.setdefault("metadata", {})["prompt_flag"] = {
            "model": provider.model,
            "features_flagged": stats["flagged"],
            "unverified_prompt_basis": stats["unverified_basis"],
        }
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return stats

    totals = {"flagged": 0, "unverified_basis": 0}
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {ex.submit(worker, t): t for t in tasks}
        for fut in as_completed(futures):
            try:
                stats = fut.result()
                ok += 1
                totals["flagged"] += stats["flagged"]
                totals["unverified_basis"] += stats["unverified_basis"]
            except Exception as e:
                failed += 1
                logger.error(f"Failed: {futures[fut][0].name}: {e}")

    logger.info(f"Done: {ok} stories ok, {failed} failed in {time.time() - start:.1f}s; "
                f"{totals['flagged']} feature values flagged as prompt-driven")
    if totals["unverified_basis"]:
        logger.warning(f"{totals['unverified_basis']} prompt_basis quotes are not verbatim substrings of the prompt")


if __name__ == "__main__":
    main()
