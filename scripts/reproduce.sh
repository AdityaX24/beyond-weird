#!/usr/bin/env bash
# Reproduce the headline numbers in the paper from a clean checkout.
#
# Requires:
#   * Python 3.10+ with the project installed (pip install -e .)
#   * API keys in .env (see .env.example) for OpenAI and Anthropic.
#   * Ollama running locally for the open-weight models. Pull both first:
#       ollama pull llama3.1:latest
#       ollama pull gemma3:12b
#
# Cost warning: a full run hits 2 commercial APIs (OpenAI, Anthropic) over
# 200 items x 3 varieties x 2 conditions = 2400 paid calls, plus an equal
# number of local Ollama calls for Llama 3.1 8B and Gemma 3 12B.
# Estimate before running.
set -euo pipefail

# Auto-activate the project venv if it exists and bw-evaluate is not on PATH.
if ! command -v bw-evaluate >/dev/null 2>&1; then
    if [[ -f .venv/bin/activate ]]; then
        # shellcheck disable=SC1091
        source .venv/bin/activate
    else
        echo "bw-evaluate not on PATH and no .venv/ found." >&2
        echo "Run: python3 -m venv .venv && source .venv/bin/activate && pip install -e ." >&2
        exit 1
    fi
fi

mkdir -p results

# Ensure the installed package is up to date with the source.
pip install -e . -q

rm -rf results
mkdir -p results

echo "==> 1/3  Running classification (4 providers x 2 conditions x 3 varieties)"
bw-evaluate \
    --benchmark data/beyond_weird_benchmark.csv \
    --out results/raw_classifications.jsonl \
    --skip-provider ollama \
    --skip-provider gemini \
    --condition direct --condition cot

echo "==> 2/3  Running LLM-as-judge over the cot meanings"
bw-judge \
    --benchmark data/beyond_weird_benchmark.csv \
    --results  results/raw_classifications.jsonl \
    --out      results/judge_scores.jsonl \
    --judge-model gpt-5.2

echo "==> 3/3  Computing accuracy, Linguistic Gap, and McNemar (Bonferroni)"
bw-metrics \
    --benchmark   data/beyond_weird_benchmark.csv \
    --results     results/raw_classifications.jsonl \
    --correctness category \
    --out-dir     results/metrics_category

bw-metrics \
    --benchmark   data/beyond_weird_benchmark.csv \
    --results     results/judge_scores.jsonl \
    --correctness judge \
    --out-dir     results/metrics_judge

echo "Done. See results/metrics_category/ and results/metrics_judge/."
