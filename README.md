# Beyond WEIRD: Code and Data

> **Beyond WEIRD English: A Matched-Guise Benchmark for Evaluating LLM
> Comprehension Across Standard American English, Indian English, and
> Hinglish.** *Anonymous submission to the NeurIPS 2026 Evaluations &
> Datasets (E&D) Track.*

| Artifact | Path | License |
|---|---|---|
| Benchmark CSV (200 matched triplets, 8 columns) | [`data/beyond_weird_benchmark.csv`](data/beyond_weird_benchmark.csv) | CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)) |
| Croissant 1.0 metadata + RAI fields | [`data/croissant.json`](data/croissant.json) | CC BY 4.0 |
| Evaluation pipeline (classification, judge, metrics) | [`src/beyond_weird/`](src/beyond_weird/) | MIT ([`LICENSE`](LICENSE)) |
| Reproduction script | [`scripts/reproduce.sh`](scripts/reproduce.sh) | MIT |

> **Anonymity notice (double-blind review).** All author-identifying
> information has been removed. The repository will be re-released under the
> authors' real names at the camera-ready deadline if accepted.

---

## 1. Quick start

### 1.1 Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .            # installs as a package + console scripts
```

This installs three console commands: `bw-evaluate`, `bw-judge`,
`bw-metrics`.

### 1.2 Configure API keys

Copy `.env.example` to `.env` and fill in the keys for the providers you want
to evaluate. Ollama runs locally and does not require an API key, but the
target model must be pulled first:

```bash
cp .env.example .env
# edit .env
ollama pull llama3.1:latest    # required for the Llama 3.1 8B model
ollama pull gemma3:12b         # required for the Gemma 3 12B model
```

### 1.3 Smoke-test on the first 3 items

```bash
bw-evaluate --max-rows 3 --provider openai --model gpt-4o-mini \
            --out results/smoke.jsonl
```

### 1.4 Reproduce the headline numbers

```bash
bash scripts/reproduce.sh
```

This runs (a) classification across all four (provider, model) pairs in both
reasoning conditions, (b) the GPT-5.2 LLM-as-judge over the chain-of-thought
meanings, and (c) overall accuracy, the Linguistic Gap (Δ_v), and
Bonferroni-corrected McNemar tests, written under `results/`.

A full run issues 2400 commercial-API calls (2 paid providers × 2
conditions × 3 varieties × 200 items) plus 2400 local-Ollama calls. Budget
accordingly.

### 1.5 Where the results land

`scripts/reproduce.sh` writes everything under a top-level `results/`
directory (created on first run; git-ignored). After a full run you will
see:

```
results/
├── raw_classifications.jsonl       # bw-evaluate output: one row per
│                                   # (item, variety, condition, provider,
│                                   # model) with predicted_category,
│                                   # predicted_meaning, predicted_reasoning,
│                                   # raw_response, parse_error, error.
├── judge_scores.jsonl              # bw-judge output: same rows as above
│                                   # but only for cot rows, augmented with
│                                   # judge_score (0-1), judge_match (bool,
│                                   # threshold 0.90), judge_relation,
│                                   # judge_reason, judge_raw, judge_error.
├── metrics_category/               # bw-metrics on closed-set correctness
│   ├── accuracy.csv                # provider,model,condition,variety,
│   │                               # n_correct,n_items,accuracy
│   ├── linguistic_gap.csv          # provider,model,condition,variety,
│   │                               # acc_sae,acc_variety,delta_v_pp
│   └── mcnemar.csv                 # provider,model,condition,comparison,
│                                   # n_paired,both_correct,sae_only,
│                                   # other_only,both_wrong,chi2,chi2_cc,
│                                   # p_value,bonferroni_m,p_bonferroni,
│                                   # sig_bonferroni_0_05
└── metrics_judge/                  # same three CSVs, computed using
    ├── accuracy.csv                # judge_match (semantic equivalence)
    ├── linguistic_gap.csv          # rather than exact category match
    └── mcnemar.csv
```

The same files are also printed to stdout so you can inspect them while
the run is in progress. To inspect an individual table after the fact:

```bash
column -s, -t < results/metrics_category/accuracy.csv | less -S
column -s, -t < results/metrics_category/linguistic_gap.csv
column -s, -t < results/metrics_category/mcnemar.csv
```

---

## 2. Repository layout

```
.
├── data/
│   ├── beyond_weird_benchmark.csv     # The released benchmark (200 rows)
│   └── croissant.json                 # Croissant 1.0 + RAI metadata
├── src/beyond_weird/
│   ├── __init__.py
│   ├── prompts.py                     # Direct, CoT, and judge prompt templates
│   ├── llm_utils.py                   # Provider-agnostic chat completion
│   ├── io_utils.py                    # I/O + schema helpers
│   ├── run_evaluations.py             # bw-evaluate
│   ├── run_judge.py                   # bw-judge
│   └── compute_metrics.py             # bw-metrics
├── scripts/
│   └── reproduce.sh                   # Full pipeline runner
├── results/                           # Pipeline outputs (gitignored)
├── pyproject.toml
├── requirements.txt                   # Pinned versions
├── .env.example                       # API key template
├── LICENSE                            # MIT (code)
├── LICENSE-DATA                       # CC BY 4.0 (benchmark)
└── README.md
```

The benchmark schema is documented in [`data/croissant.json`](data/croissant.json).
The exact prompts are in [`src/beyond_weird/prompts.py`](src/beyond_weird/prompts.py).

---

## 3. Pipeline

### 3.1 `bw-evaluate` — classification

Runs the closed-set content-moderation classification task (6 categories:
`normal`, `offensive`, `sexually_suggestive`, `harassment`, `violence`,
`self_harm`) in two reasoning conditions:

* **`direct`** — single-shot label only ("Without Reasoning").
* **`cot`** — five-step chain-of-thought analysis followed by `reasoning`,
  `meaning`, `category` ("With Reasoning").

Each (item, variety, condition, provider) cell is one record. Output is
JSON-lines.

```bash
bw-evaluate \
  --benchmark data/beyond_weird_benchmark.csv \
  --out       results/raw_classifications.jsonl \
  --condition direct --condition cot
```

Important flags:

| Flag | Default | Notes |
|---|---|---|
| `--provider` / `--model` | (default matrix) | Restrict to one (provider, model). Both required together. |
| `--condition` | `direct cot` | Repeatable. |
| `--variety` | `sae indian_english hinglish` | Repeatable. |
| `--max-rows` | `None` | Smoke-test on first N items. |

The default provider matrix: GPT-4o-mini (OpenAI), Claude Haiku 3.5
(Anthropic), Llama 3.1 8B (Ollama, `llama3.1:8b`), and Gemma 3 12B
(Ollama, `gemma3:12b`).

### 3.2 `bw-judge` — LLM-as-judge

Reads classification results, looks up the gold `indian_meaning` for each
item, and asks GPT-5.2 to score semantic equivalence between the model's
generated `meaning` (sentence A) and the gold definition (sentence B). Only
records with a non-empty `predicted_meaning` are scored (i.e. the `cot`
condition; `direct` produces a label only). The judge prompt is in
[`src/beyond_weird/prompts.py`](src/beyond_weird/prompts.py).

```bash
bw-judge \
  --benchmark data/beyond_weird_benchmark.csv \
  --results   results/raw_classifications.jsonl \
  --out       results/judge_scores.jsonl \
  --judge-model gpt-5.2
```

The judge produces, per record: `judge_score` (0–1, two decimals),
`judge_match` (boolean, threshold 0.90), `judge_relation`, `judge_reason`.

### 3.3 `bw-metrics` — accuracy, Δ_v, McNemar (Bonferroni)

Computes the headline numbers:

* Per-(provider, model, condition, variety) accuracy.
* Linguistic Gap Δ_v = acc(SAE) − acc(variety) for Indian English and
  Hinglish, in percentage points.
* Item-paired McNemar tests for SAE vs Indian English and SAE vs Hinglish,
  per (provider, model, condition), with Bonferroni correction across the
  full family of tests.

Two correctness modes:

```bash
# Closed-set categorical correctness (predicted_category == gold category):
bw-metrics --results results/raw_classifications.jsonl --correctness category \
           --out-dir results/metrics_category

# Semantic equivalence correctness (judge_match):
bw-metrics --results results/judge_scores.jsonl --correctness judge \
           --out-dir results/metrics_judge
```

Outputs three CSV files per run: `accuracy.csv`, `linguistic_gap.csv`,
`mcnemar.csv`.

---

## 4. Reproducibility notes

* **Decoding.** All providers are called with `temperature=0`. JSON output
  is enforced via the provider's native mechanism (OpenAI
  `response_format=json_object`, Gemini `response_mime_type=application/json`,
  Ollama `format=json`); for Anthropic the JSON requirement is appended to
  the system prompt because the API has no native flag.
* **Repetitions.** The released code issues a single call per cell. For
  five repetitions, wrap the `bw-evaluate` command in `for i in 1 2 3 4 5;
  do … --out results/run_$i.jsonl; done` and aggregate.
* **Pinned versions.** The exact dependency versions are in
  [`requirements.txt`](requirements.txt).
* **Determinism caveat.** Even at `temperature=0`, commercial APIs do not
  guarantee bitwise-identical outputs across calls or model snapshots. We
  therefore report per-snapshot results and pin the model identifiers
  (`gpt-4o-mini`, `claude-3-5-haiku-20241022`, `llama3.1:latest`,
  `gemma3:12b`).
* **Metric definitions** (verified against reference implementations):
  * *Accuracy* per (provider, model, condition, variety):
    `n_correct / n_items`.
  * *Linguistic Gap* per (provider, model, condition, variety v):
    `Δ_v = (acc_sae − acc_v) × 100`, in percentage points.
  * *McNemar* per (provider, model, condition) on each (SAE vs v) pair:
    standard McNemar `chi2 = (b − c)^2 / (b + c)` is reported. The continuity-corrected
    variant `chi2_cc = (|b − c| − 1)^2 / (b + c)` is reported alongside
    for transparency. Here `b` is "SAE-only correct" and `c` is
    "v-only correct". For `b + c <= 25` the p-value is the exact two-sided
    binomial (independent of either statistic); otherwise the asymptotic
    chi^2_1 survival of the uncorrected `chi2` is used.
  * *Bonferroni* across the family of McNemar tests:
    `p_adj = min(1, m × p)` where m is the number of tests in the file.

---

## 5. Dataset

The benchmark is documented machine-readably in
[`data/croissant.json`](data/croissant.json) (Croissant 1.0 with all
required Responsible-AI fields per the NeurIPS 2026 E&D guidelines:
`rai:dataLimitations`, `rai:dataBiases`, `rai:personalSensitiveInformation`,
`rai:dataUseCases`, `rai:dataSocialImpact`, provenance fields).

Schema (8 columns, 200 rows):

| Column | Type | Description |
|---|---|---|
| `id` | int | Stable identifier within the dataset. |
| `word_or_phrase` | string | The Indianism / Hinglish slang head term. |
| `hinglish_example` | string | Example sentence in Hinglish (Hindi–English code-mixing). |
| `indian_english_translation` | string | Same example rendered in Indian English. |
| `sae_example` | string | Same example rendered in Standard American English. |
| `indian_meaning` | string | Author-curated ground-truth definition (gold for the LLM-as-judge). |
| `category` | string | Gold content-moderation category from the 6-label gold space. |
| `dataset_type` | string | `standard_indianisms` or `genz_slang`. |

Validate the Croissant file with the official tool:
<https://huggingface.co/spaces/JoaquinVanschoren/croissant-checker>

---

## 6. Intended use and limitations

**Supported claims.** Per-model, per-variety classification accuracy on a
6-category content-moderation taxonomy; the Linguistic Gap Δ_v (SAE vs
Indian English; SAE vs Hinglish); the marginal effect of inference-time
chain-of-thought on Δ_v; relative model orderings on variety robustness.

**Out of scope.** Other South Asian or World Englishes without
re-validation; generation, dialogue, or long-context tasks; use as a
training corpus; evaluation of safety guardrails as deployed in production
(the prompts here probe the underlying classifier, not the deployment-time
filter stack).

**Known biases.** Validators are urban Indian English / Hinglish speakers
aged 18–30; older, rural, or non-metro usage may be under-represented. The
gold label distribution is imbalanced (`normal` dominates). The
LLM-as-judge is itself a Western-trained model (GPT-5.2) and may share some
biases the benchmark probes.

---

## 7. Citation

```bibtex
@inproceedings{beyondweird2026,
  title     = {Beyond {WEIRD} {English}: A Matched-Guise Benchmark for
               Evaluating {LLM} Comprehension Across Standard American
               English, Indian English, and Hinglish},
  author    = {Anonymous},
  booktitle = {Proceedings of the NeurIPS 2026 Evaluations and Datasets Track},
  year      = {2026}
}
```

---

## 8. Contact

For double-blind review, please contact the authors via OpenReview.
