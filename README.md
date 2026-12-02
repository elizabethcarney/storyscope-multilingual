# storyscope-multilingual
Story generation stage extracted from [storyscope](https://github.com/jenna-russell/storyscope) (commit `b82d935`, `storyscope/1_story_generation`), renamed to `story_generation` so it is importable.

## Setup

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." >> .env          # gitignored
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env   # only needed for Claude generation
set -a; source .env; set +a
```

## Generate stories

```bash
python -m storyscope.story_generation.generate_stories \
    --prompts prompts.json --output-dir outputs/stories --config config/models.yaml --parallel 4
```

### In another language

1. Translate the prompts (see below) to `data/prompts_train_<language>.json`.
2. Check the language has a system prompt in `storyscope/story_generation/prompt_translations.json` (`english`, `mandarin_chinese`, `kannada`).
3. Run with `--language` (`{language}` in `--prompts` is replaced by it):

```bash
python -m storyscope.story_generation.generate_stories \
    --prompts 'data/prompts_train_{language}.json' --language kannada \
    --output-dir data/stories_kannada --max-stories 3 --parallel 3
```

Drop `--max-stories` for the full set; `--resume` skips finished stories.

### With Claude Sonnet 4.6

Stories are generated with GPT by default (set in `config/models.yaml`). To generate with `claude-sonnet-4-6` through the Anthropic API instead, set `ANTHROPIC_API_KEY` in `.env` and pass `--claude-sonnet-4-6`:

```bash
python -m storyscope.story_generation.generate_stories \
    --prompts 'data/prompts_train_{language}.json' --language kannada \
    --output-dir data/stories_kannada --claude-sonnet-4-6 --max-stories 3 --parallel 3
```

- **Output folder:** Claude stories are saved separately. Unless the folder's name already contains `claude`, `_claude` is appended (the command above writes to `data/stories_kannada_claude`). The final path is logged at startup, and `--resume` checks that folder.
- **Flags:** `--claude-sonnet-4-6` cannot be combined with `--provider` or `--model`. Selecting Claude with `--provider anthropic --model ...` instead does not rename the output folder.
- **Settings:** `max_tokens` comes from the `story_generation` stage in the config. Extended thinking is not enabled, and `reasoning_effort` applies only to OpenAI.
- **Incomplete stories:** a response that hits the token limit or is refused is logged as failed and not saved as `story.txt`.
- **Speed:** in a test of 3 Kannada stories run in parallel, they finished after about 9-19 minutes. Use `--resume` to continue an interrupted run.

To extract features from these stories (still with GPT), see `--source claude` under [Feature application](#feature-application).

## Translate prompts

```bash
python scripts/translate_prompts.py \
    --input data/prompts_train.json --output data/prompts_train_kannada.json --language Kannada
```

Use `--mode text` for system prompts / other JSON strings, `--limit N` to test on a few.

## Feature application

```bash
python -m storyscope.feature_application.apply_features \
    --csv <stories.parquet> --taxonomy data/taxonomy.json --output-dir outputs/features --config config/models.yaml
```

To run on a directory of generated stories (`<id>_<title>/story.txt`) and only some features, use `--stories-dir` and `--feature-ids` (`--source` labels the stories, default `gpt`):

```bash
python -m storyscope.feature_application.apply_features \
    --stories-dir data/stories_kannada --taxonomy data/taxonomy.json \
    --output-dir outputs/features_kannada --config config/models.yaml \
    --feature-ids STY_ALL_017 PLT_STR_003 TMP_ORD_010 AGENT_EMO_009 SIT_MET_002 PLT_MOR_002 SET_LOC_011 PER_DIA_001
```

Add `--evidence` to also get verbatim supporting quotes and reasoning for each feature (each feature becomes `{"value", "evidence", "reasoning"}`), or `--reasoning` to get reasoning without quotes (`{"value", "reasoning"}`). The two flags are mutually exclusive. Use a separate `--output-dir` for each mode.

Feature application uses the `feature_application` model in the config (GPT), whichever model wrote the stories. For Claude-written stories, pass `--source claude`:

```bash
python -m storyscope.feature_application.apply_features \
    --stories-dir data/stories_kannada_claude --source claude \
    --taxonomy data/taxonomy.json --config config/models.yaml \
    --output-dir outputs/features_kannada_reasoning --reasoning
```

Results are written to `<output-dir>/<source>/`, so GPT and Claude stories can share an output folder. Omitting `--source claude` writes to `gpt/` and can overwrite GPT results.

### Flag prompt-driven features (post-hoc)

Some feature values come from the writing prompt rather than the writer's choices, for example an allusion to Brer Rabbit in a story whose prompt asks for a Brer Rabbit tale. After a feature application run (best with `--reasoning`), create a second set of feature JSONs with these flagged:

```bash
python -m storyscope.feature_application.flag_prompt_driven \
    --features-dir outputs/features_english_reasoning --stories-dir data/stories_english \
    --taxonomy data/taxonomy.json --output-dir outputs/features_english_reasoning_promptflag \
    --config config/models.yaml
```

Run it once per language, pointing `--features-dir` at that run's output and `--stories-dir` at the stories it was run on (e.g. `outputs/features_kannada_reasoning` with `data/stories_kannada`). `--output-dir` must differ from `--features-dir`.

For each story, the model gets the writing prompt and, for all of the story's features at once, the feature's definition (name, question, allowed values), the assigned value and its reasoning. It does not see the story. Every feature in the new files keeps its existing fields and gains:

- `prompt_driven`: true if the value is mainly a direct consequence of something the prompt explicitly specifies, false if it reflects the writer's own choices
- `prompt_basis`: the prompt's own words behind the value (empty when false)
- `prompt_reasoning`: a short explanation of the decision

The input files are not changed: results go to `--output-dir` with the same layout (`<source>/prompt_<id>__<title>.features.json`), and `metadata.prompt_flag` records how many features were flagged. Writing prompts are read from `metadata.json` in `--stories-dir`, or from a `prompt` column via `--csv`. The model is the `feature_application` one in the config. Use `--resume` to skip stories already done. The annotation viewer does not display these fields yet.

## Annotation viewer

Build a standalone HTML page that highlights each feature's evidence in the story, shows the model's value and reasoning, and lets humans record their own values:

```bash
python -m storyscope.viewer.build_viewer \
    --stories-dir data/stories_kannada --features-dir outputs/features_kannada_evidence \
    --taxonomy data/taxonomy.json --output viewer.html
```

Stories are paired with `prompt_<id>__*.features.json` by the first number in the story's file or folder name, so `--features-dir` should come from an `--evidence` run (`--reasoning` output has no quotes to highlight). If it holds both `gpt/` and `claude/` results, point `--features-dir` at one of those subfolders, because both use the same prompt numbers. Open `viewer.html` in a browser: pick a feature to see its evidence highlighted, choose your own value (Blind mode hides the model's answer until you do), and use Export for JSON/CSV. Annotations are saved in the browser as you work.
