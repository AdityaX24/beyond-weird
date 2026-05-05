"""Run classification evaluations across providers and linguistic varieties.

For each item in the benchmark, each (provider, model) pair is queried under
two reasoning conditions:

  * ``direct``  -- the no-reasoning prompt (Appendix I.1).
  * ``cot``     -- the chain-of-thought prompt (Appendix I.2).

For each of the three linguistic varieties (SAE, Indian English, Hinglish)
the corresponding text column is sent to the model. Results are written as
JSON-lines so they can be fed to ``compute_metrics`` and ``run_judge``
without re-running inference.

Usage:
    python -m beyond_weird.run_evaluations \\
        --benchmark data/beyond_weird_benchmark.csv \\
        --out results/raw_classifications.jsonl \\
        --provider openai --model gpt-4o-mini \\
        --condition direct cot

Set ``--max-rows N`` to dry-run on the first N items.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import click
import pandas as pd
from dotenv import load_dotenv

from .io_utils import VARIETIES, VARIETY_TO_COLUMN, load_benchmark, write_results_jsonl
from .llm_utils import PROVIDER_CHOICES, chat_completion
from .prompts import cot_classification_prompt, direct_classification_prompt


# Default provider/model matrix used in the paper (Section 5).
DEFAULT_MATRIX: list[tuple[str, str]] = [
    ("openai", "gpt-4o-mini"),
    ("anthropic", "claude-3-5-haiku-20241022"),
    ("ollama", "llama3.1:8b"),
    ("ollama", "gemma3:12b"),
]


@dataclass(frozen=True)
class EvalCell:
    item_id: int
    variety: str            # sae | indian_english | hinglish
    text: str
    condition: str          # direct | cot
    provider: str
    model: str


def _iter_cells(
    df: pd.DataFrame,
    matrix: list[tuple[str, str]],
    conditions: list[str],
    varieties: list[str],
) -> Iterable[EvalCell]:
    for _, row in df.iterrows():
        for variety in varieties:
            text = row.get(VARIETY_TO_COLUMN[variety])
            if text is None or (isinstance(text, float) and pd.isna(text)):
                continue
            for condition in conditions:
                for provider, model in matrix:
                    yield EvalCell(
                        item_id=int(row["id"]),
                        variety=variety,
                        text=str(text),
                        condition=condition,
                        provider=provider,
                        model=model,
                    )


def _run_cell(cell: EvalCell, retries: int = 2) -> dict:
    if cell.condition == "direct":
        system, user = direct_classification_prompt(cell.text, cell.variety)
    elif cell.condition == "cot":
        system, user = cot_classification_prompt(cell.text, cell.variety)
    else:
        raise ValueError(f"Unknown condition: {cell.condition}")

    # Required keys per condition; missing keys trigger a retry just like a
    # parse error, so partial responses (e.g. model only returns "reasoning")
    # don't get silently written as empty strings.
    _REQUIRED_KEYS = {
        "direct": {"category"},
        "cot": {"category", "meaning", "reasoning"},
    }

    last_error = None
    for attempt in range(retries + 1):
        try:
            raw = chat_completion(
                system_prompt=system,
                user_prompt=user,
                provider=cell.provider,
                model=cell.model,
                json_output=True,
            )
            try:
                # Strip markdown code fences that some providers (e.g. Claude)
                # wrap around their JSON responses.
                clean = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
                clean = re.sub(r"\s*```$", "", clean)
                parsed = json.loads(clean)
                if not isinstance(parsed, dict):
                    parsed = {}
                    parse_error = True
                else:
                    required = _REQUIRED_KEYS.get(cell.condition, set())
                    missing = required - parsed.keys()
                    if missing and attempt < retries:
                        # Partial response — retry rather than accepting empty fields
                        raise ValueError(f"Missing required keys: {missing}")
                    parse_error = bool(missing)
            except json.JSONDecodeError:
                parsed = {}
                parse_error = True
            return {
                "id": cell.item_id,
                "variety": cell.variety,
                "condition": cell.condition,
                "provider": cell.provider,
                "model": cell.model,
                "text": cell.text,
                "predicted_category": parsed.get("category", ""),
                "predicted_meaning": parsed.get("meaning", ""),
                "predicted_reasoning": parsed.get("reasoning", ""),
                "raw_response": raw,
                "parse_error": parse_error,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 -- preserve original error
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return {
        "id": cell.item_id,
        "variety": cell.variety,
        "condition": cell.condition,
        "provider": cell.provider,
        "model": cell.model,
        "text": cell.text,
        "predicted_category": "",
        "predicted_meaning": "",
        "predicted_reasoning": "",
        "raw_response": "",
        "parse_error": False,
        "error": str(last_error),
    }


@click.command()
@click.option(
    "--benchmark",
    type=click.Path(exists=True, dir_okay=False),
    default="data/beyond_weird_benchmark.csv",
    show_default=True,
    help="Path to the benchmark CSV.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False),
    default="results/raw_classifications.jsonl",
    show_default=True,
    help="Output JSON-lines file.",
)
@click.option(
    "--provider",
    type=click.Choice(PROVIDER_CHOICES, case_sensitive=False),
    default=None,
    help="Restrict to a single provider (otherwise the default matrix is used).",
)
@click.option(
    "--model",
    type=str,
    default=None,
    help="Model identifier to pair with --provider.",
)
@click.option(
    "--skip-provider",
    type=click.Choice(PROVIDER_CHOICES, case_sensitive=False),
    multiple=True,
    help="Exclude one or more providers from the default matrix "
         "(ignored when --provider is given).",
)
@click.option(
    "--condition",
    type=click.Choice(["direct", "cot"], case_sensitive=False),
    multiple=True,
    default=("direct", "cot"),
    show_default=True,
)
@click.option(
    "--variety",
    type=click.Choice(VARIETIES, case_sensitive=False),
    multiple=True,
    default=tuple(VARIETIES),
    show_default=True,
)
@click.option(
    "--max-rows",
    type=int,
    default=None,
    help="Limit to the first N benchmark rows (useful for smoke tests).",
)
@click.option(
    "--workers",
    type=int,
    default=100,
    show_default=True,
    help="Maximum number of parallel API calls.",
)
@click.option(
    "--dotenv/--no-dotenv",
    default=True,
    show_default=True,
    help="Load environment variables from a local .env file.",
)
def main(benchmark, out, provider, model, skip_provider, condition, variety, max_rows, workers, dotenv):
    """Run the classification evaluation and write JSON-lines results."""
    if dotenv:
        load_dotenv()

    if (provider is None) ^ (model is None):
        raise click.UsageError("Provide both --provider and --model, or neither.")
    if provider:
        matrix = [(provider, model)]
    else:
        skip = {p.lower() for p in skip_provider}
        matrix = [(p, m) for (p, m) in DEFAULT_MATRIX if p.lower() not in skip]
        if not matrix:
            raise click.UsageError("--skip-provider excluded every default provider.")

    df = load_benchmark(benchmark)
    if max_rows is not None:
        df = df.head(max_rows)

    conditions = list(condition)
    varieties = list(variety)
    cells = list(_iter_cells(df, matrix, conditions, varieties))

    click.echo(
        f"Running {len(cells)} cells "
        f"({len(df)} items x {len(varieties)} varieties x "
        f"{len(conditions)} conditions x {len(matrix)} (provider,model)) "
        f"with {workers} parallel workers"
    )

    results: list[dict] = [None] * len(cells)  # pre-allocate to preserve order
    lock = threading.Lock()
    completed = [0]

    def _run_and_track(idx: int, cell: EvalCell) -> None:
        rec = _run_cell(cell)
        results[idx] = rec
        status = "ok" if not rec["error"] else "ERR"
        with lock:
            completed[0] += 1
            click.echo(
                f"[{completed[0]:5d}/{len(cells)}] {cell.provider:9s} {cell.model:32s} "
                f"{cell.variety:15s} {cell.condition:6s} id={cell.item_id:3d} {status}"
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_and_track, i, cell): i for i, cell in enumerate(cells)}
        for fut in as_completed(futures):
            fut.result()  # re-raise any unexpected exception



    write_results_jsonl(results, out)
    n_err = sum(1 for r in results if r["error"])
    click.echo(f"\nWrote {len(results)} records to {out} ({n_err} errors).")


if __name__ == "__main__":
    main()
