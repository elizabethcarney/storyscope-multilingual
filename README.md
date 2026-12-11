# storyscope-multilingual

Do narrative features of AI-written fiction differ by language? This repo extends [StoryScope](https://github.com/jenna-russell/storyscope) to **English, Mandarin Chinese and Kannada**, using 100 matched writing prompts, stories from GPT and Claude, and eight StoryScope features.

The story generation stage was extracted from StoryScope (`storyscope/1_story_generation`, renamed to `story_generation`)

## Pipeline

| Step | What it does | Module | Calls a model? |
|---|---|---|---|
| 1 | Translate the writing prompts | `story_generation.translate_prompts` | yes |
| 2 | Generate stories | `story_generation.generate_stories` | yes |
| 3 | Label features with two annotators | `feature_application.apply_features` | yes |
| 4 | Find features that the prompt itself determines | `feature_application.prompt_level_filter` | yes (`sample`) |
| 5 | Choose an annotator for each feature | `analysis.annotator_agreement` | no |
| 6 | Test for differences between languages | `analysis.language_significance` | no |
| 7 | Test for differences between GPT and Claude | `analysis.model_significance` | no |
| 8 | Draw the figures | `analysis.export_human_features`, `analysis.stacked_figures` | no |

Run every command from the repository root. The stories, labels and filter results are saved in `data/` and `outputs/`, so **steps 5-8 reproduce the results without any API calls**.

## Setup

```bash
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." >> .env          # gitignored
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
set -a; source .env; set +a
```

Steps 5 and 8 also need StoryScope's released feature table at `../storyscope/data/storyscope_features.parquet`.

## 1. Translate prompts

```bash
python -m storyscope.story_generation.translate_prompts \
    --input data/prompts_train.json --output data/prompts_train_kannada.json --language Kannada
```

Use `--limit N` to test on a few, and `--mode text` for system prompts or other JSON strings. Re-running resumes where it stopped.

## 2. Generate stories

The 100 prompts used here are listed in `data/selected_ids_100.json`, and their translations are in `data/prompts_100_<language>.json`.

```bash
# GPT (the default, set in config/models.yaml)
python -m storyscope.story_generation.generate_stories \
    --prompts 'data/prompts_100_{language}.json' --language kannada \
    --output-dir data/stories_kannada --parallel 4 --resume

# Claude Sonnet 4.6, with a higher output limit for long stories
python -m storyscope.story_generation.generate_stories \
    --prompts 'data/prompts_100_{language}.json' --language kannada \
    --output-dir data/stories_kannada_claude --claude-sonnet-4-6 \
    --config config/models_claude_long.yaml --parallel 4 --resume
```

- **Languages:** `--language` picks the system prompt from `storyscope/story_generation/prompt_translations.json` (`english`, `mandarin_chinese`, `kannada`) and fills in `{language}` in `--prompts`.
- **English:** the English stories were not generated here. They are the GPT and Claude stories from the StoryScope release.
- **Claude output folder:** if the folder name doesn't contain `claude`, `_claude` is appended. `--claude-sonnet-4-6` cannot be combined with `--provider` or `--model`.
- **Incomplete stories:** a response that hits the token limit or is refused is logged as failed and not saved. Very long requests fail most often in Kannada.
- **Testing:** `--max-stories 3` generates only a few.

Each story is saved as `<id>_<title>/story.txt` with a `metadata.json`. The folders used for the results are:

| Language | GPT | Claude |
|---|---|---|
| English | `data/stories_english` | `data/stories_english_claude` |
| Mandarin | `data/stories_mandarin` | `data/stories_mandarin_claude` |
| Kannada | `data/stories_kannada` | `data/stories_kannada_claude` |

## 3. Label features

Every story is labeled twice: by Claude Haiku 5.5 (`config/models_haiku.yaml`) and by GPT-5.4-mini (`config/models_mini.yaml`).

```bash
FEATURES=(STY_ALL_017 PLT_STR_003 TMP_ORD_010 AGENT_EMO_009 SIT_MET_002 PLT_MOR_002 SET_LOC_011 PER_DIA_001)

for annotator in haiku mini; do
  for spec in "english stories_english gpt" "english stories_english_claude claude" \
              "mandarin stories_mandarin gpt" "mandarin stories_mandarin_claude claude" \
              "kannada stories_kannada gpt" "kannada stories_kannada_claude claude"; do
    read -r language folder source <<< "$spec"
    python -m storyscope.feature_application.apply_features \
        --stories-dir data/$folder --source $source --ids data/selected_ids_100.json \
        --taxonomy data/taxonomy.json --config config/models_$annotator.yaml \
        --output-dir outputs/features_${language}_reasoning_$annotator \
        --feature-ids "${FEATURES[@]}" --reasoning --resume --parallel 8
  done
done
```

Results go to `<output-dir>/<source>/prompt_<id>__<title>.features.json`. Always pass `--source claude` for Claude stories, or they can overwrite the GPT results.

Other options:
- `--reasoning` returns `{"value", "reasoning"}` for each feature. `--evidence` also returns verbatim supporting quotes (use a separate `--output-dir`).
- `--csv <stories.parquet>` labels stories from a table instead of a folder.
- `--dry-run` shows what would be processed.

To estimate token usage before a run:

```bash
python -m storyscope.feature_application.estimate_feature_tokens <stories.parquet>
```

## 4. Prompt-level filter

Some features are decided by the writing prompt: a story set entirely in one room has no choice about location variety. For each prompt, the model sees only the prompt and the feature definitions (never a story) and says which values the prompt *requires*. It is asked 5 times, and the prompt is dropped for a feature if at least 3 answers require a value. It is then left out for that feature in every language.

```bash
# Haiku
python -m storyscope.feature_application.prompt_level_filter sample \
    --ids data/selected_ids_100.json --samples 5 \
    --config config/models_haiku.yaml --out data/prompt_level_votes_english_haiku.json
python -m storyscope.feature_application.prompt_level_filter decide \
    --votes data/prompt_level_votes_english_haiku.json \
    --out data/prompt_level_filter_5vote_haiku.json

# GPT-5.4-mini
python -m storyscope.feature_application.prompt_level_filter sample \
    --ids data/selected_ids_100.json --samples 5 \
    --config config/models_mini.yaml --out data/prompt_level_votes_english.json
python -m storyscope.feature_application.prompt_level_filter decide \
    --votes data/prompt_level_votes_english.json \
    --out data/prompt_level_filter_5vote.json
```

`sample` overwrites its `--out` file, so skip it if you only want to reuse the saved votes.

To summarise the filter (no model calls):

```bash
python -m storyscope.analysis.filter_summary
```

This saves `outputs/results/prompt_filter.csv` (prompts dropped and kept per feature and annotator) and `outputs/results/prompt_filter_stability.csv` (how often two independent groups of 1, 3 or 5 samples reach the same decision, from the 10-sample GPT-5.4-mini votes).

## 5. Choose an annotator per feature

```bash
python -m storyscope.analysis.annotator_agreement
```

Compares both annotators with StoryScope's released labels on the 200 English AI stories. For each feature, the one with the higher exact agreement is used for all three languages. Writes `data/annotator_choice.json`, which steps 6-8 read, and saves the exact agreement and Cohen's κ of both annotators to `outputs/results/annotator_agreement.csv`. The reference labels are themselves model output, so this measures consistency with StoryScope, not accuracy.

| Chosen annotator | Features |
|---|---|
| Claude Haiku 5.5 | dialogue proportion, emotion expression, moral stance, chronological discontinuity, subplot density |
| GPT-5.4-mini | location variety, allusion density, direct address |

## 6. Test for language differences

```bash
python -m storyscope.analysis.language_significance
```

Paired permutation tests between each pair of languages, on the prompts that survive the filter for each feature, with Holm correction over all 24 tests. Results are saved to `outputs/results/language_significance_<annotator>[_all_stories].csv` (the main result is `language_significance_best.csv`).

- `--all-stories` skips the filter.
- `--annotator haiku` or `--annotator mini` uses one annotator for every feature, as a robustness check.

## 7. Test for differences between GPT and Claude

```bash
python -m storyscope.analysis.model_significance
```

The same paired permutation test, comparing the two story models on the same prompts. Each model's value is averaged over its English, Mandarin and Kannada stories, with Holm correction over the 8 features. The per-language gaps are reported too, to show whether a difference points the same way in every language. `--all-stories` and `--annotator` work as in step 6, and results are saved to `outputs/results/model_significance_<annotator>[_all_stories].csv`.

## 8. Figures

```bash
python -m storyscope.analysis.export_human_features \
    --output-dir outputs/features_english_human_100/human

for mode in gpt claude aggregate; do
  python -m storyscope.analysis.stacked_figures $mode \
      outputs/figures/prompt_driven_stacked_best_labeler/$mode \
      --ids data/selected_ids_100.json --human-dir outputs/features_english_human_100/human
done
```

One figure per feature: all stories on the left, and prompt-determined stories left out on the right. The human column uses StoryScope's labels, so it is not directly comparable with the model columns.

## Annotation viewer

Builds a standalone HTML page that highlights each feature's evidence in the story, shows the model's value and reasoning, and lets people record their own values.

```bash
python -m storyscope.viewer.build_viewer \
    --stories-dir experimental/data/stories_kannada_selected --features-dir experimental/outputs/features_kannada_selected_evidence/gpt \
    --taxonomy data/taxonomy.json --output viewers/viewer_kannada_selected.html
```

`--features-dir` should come from an `--evidence` run, since `--reasoning` output has no quotes to highlight. If it holds both `gpt/` and `claude/` results, point it at one of them. Open the page in a browser, pick a feature, and choose your own value (Blind mode hides the model's answer until you do). Export gives JSON or CSV.

Built pages are kept in `viewers/` (the default `--output` is `viewers/viewer.html`):
- `viewers/viewer_kannada_selected.html`: the two Kannada stories (1081 and 1107) used for the human check
- `viewers/viewer.html`: an earlier test page built from an English story

## Layout

```
storyscope/
  story_generation/      translate prompts, generate stories
  feature_application/   label features, prompt-level filter, token estimate
  analysis/              annotator choice, language and model significance tests, figures
  providers/             model APIs
  viewer/                human annotation page
config/                  which model each stage uses
data/                    prompts, stories, taxonomy, filter results used in the final results
outputs/                 final results: feature labels, figures, and result tables (results/)
viewers/                 built annotation viewer pages
experimental/            earlier and exploratory work, not used in the final results
  data/                  other prompt and story sets
  outputs/               other runs and figures
```
