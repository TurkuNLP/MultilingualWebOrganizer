"""Check WO-mix evaluation samples for items that appear, with their answer, among their own few-shot examples.

Our lm-eval leaves the evaluated item out of its own few-shot examples only when the task's
`fewshot_split` equals its `test_split` (lm_eval/api/task.py, `fewshot_context`). Tasks that draw
examples from the split they evaluate without setting it could show the item itself, with its
answer (found 2026-12-17 in lm-eval's INCLUDE and Global PIQA and in our FIN-bench v2 copies; see
scripts/model_evaluation/lm_eval_tasks/README.md). This script reads the `--log_samples` output of
`hpc/roihu/eval_pretrained_lm.sh` and, for every row of the selected tasks:

- finds the few-shot examples that repeat the item's own prompt (its text, i.e. INCLUDE/ARC
  question, GoldenSwag query or Global PIQA prompt, through to the answer cue, so with INCLUDE's
  options in the letter version), and reads the answer each of them shows;
- counts the row as leaked if one of them shows the item's correct answer. Examples that share the
  prompt but show another answer are counted separately and not failed: in the cloze INCLUDE, for
  example, the prompt is only the question, and many Finnish questions share a generic stem such
  as "Mikä seuraavista väittämistä ei pidä paikkaansa?" with other options and answers.

It also checks that each task's results file records `fewshot_split` equal to `test_split`
(unless --skip-split-check), and, for full runs, that the contexts are identical at the first and
last checkpoint of both runs, so that the result holds for every checkpoint in between (the
few-shot draws depend only on the seed and the data). It exits with an error if any row leaked.

Usage, from the repository root:
    # Full runs: first and last checkpoint of both runs of each language
    python scripts/model_evaluation/check_fewshot_self_leaks.py --setting fewshot5_noleak
    python scripts/model_evaluation/check_fewshot_self_leaks.py --setting fewshot5_extra --tasks include_
    # LIMIT test runs (newest results of the treatment run)
    python scripts/model_evaluation/check_fewshot_self_leaks.py --setting fewshot5_noleak --limit 20
    # The original tasks, run without fewshot_split (expected to fail: 25 Finnish INCLUDE leaks)
    python scripts/model_evaluation/check_fewshot_self_leaks.py --setting fewshot5 --tasks include_ \
        --languages fin --skip-split-check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LOGGER = logging.getLogger("check_fewshot_self_leaks")

DEFAULT_RESULTS_ROOT = Path("results/evals/pretraining")
# Language code: (model size directory, treatment run). The baseline run is "<treatment run>_base".
RUNS = {
    "deu": ("0.4B-WO-mix", "deu_Latn"),
    "spa": ("0.4B-WO-mix", "spa_Latn"),
    "hun": ("0.4B-WO-mix", "hun_Latn"),
    "fin": ("0.4B-WO-mix", "fin_Latn"),
    "eus": ("0.1B-WO-mix", "eus_Latn"),
}
BASELINE_SUFFIX = "_base"
# Leaf task name prefix: the doc field holding the item's own text.
TEXT_FIELD = {"include_": "question", "global_piqa_": "prompt", "goldenswag_": "query", "arc_challenge_": "question"}
FEWSHOT_DELIMITER = "\n\n"


@dataclass
class TaskCounts:
    """Counts for one leaf task in one results file.

    Attributes:
        rows: Rows checked.
        leaked: Rows with an example that repeats the item's prompt and shows its correct answer.
        same_prompt: Rows with an example that repeats the item's prompt but shows another answer.
        same_text: Rows whose text recurs in an example only as part of a different prompt.
        hashes: SHA-1 of each row's context, keyed by "<leaf>/<doc_id>".
    """

    rows: int = 0
    leaked: int = 0
    same_prompt: int = 0
    same_text: int = 0
    hashes: dict[str, str] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", required=True, help="Setting directory, e.g. fewshot5_noleak")
    parser.add_argument("--tasks", default=",".join(TEXT_FIELD),
                        help="Comma-separated prefixes of the leaf tasks to check (default: %(default)s)")
    parser.add_argument("--languages", default=",".join(RUNS),
                        help="Comma-separated language codes (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Check the LIMIT test runs under tests/limit<LIMIT>/ instead of the full runs")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="Evaluation results root (default: %(default)s)")
    parser.add_argument("--skip-split-check", action="store_true",
                        help="Do not require fewshot_split == test_split (for results of the original tasks)")
    return parser.parse_args()


def prefix_of(name: str, prefixes: list[str]) -> str | None:
    """The first prefix that the name starts with, or None."""
    return next((prefix for prefix in prefixes if name.startswith(prefix)), None)


def check_row(record: dict, text_field: str, label: str) -> str | None:
    """Classify one sample row.

    Returns:
        "leaked", "same_prompt" or "same_text" (see `TaskCounts`), or None if the item's text
        occurs only once in its context.

    Raises:
        ValueError: If the item's text is empty or not in its context, or the row has no
            choices or no valid target.
    """
    text = str(record["doc"][text_field]).strip()
    context = record["arguments"]["gen_args_0"]["arg_0"]
    last = context.rfind(text)
    if not text or last < 0:
        raise ValueError(f"{label} doc {record['doc_id']}: item text not found in its context")
    if context.find(text) == last:
        return None
    # The item's own prompt runs from its text to the end of the context (the answer cue).
    prompt = context[last:]
    keys = sorted(record["arguments"], key=lambda key: int(key.rsplit("_", 1)[1]))   # gen_args_<i>
    choices = [record["arguments"][key]["arg_1"].strip() for key in keys]
    target = record["target"]
    if isinstance(target, str) and target.isdigit():
        target = int(target)
    if not choices or not isinstance(target, int) or not 0 <= target < len(choices):
        raise ValueError(f"{label} doc {record['doc_id']}: unexpected target {target!r} for {len(choices)} choices")
    shown = []
    start = context.find(prompt)
    while 0 <= start < last:
        shown.append(context[start + len(prompt):].split(FEWSHOT_DELIMITER, 1)[0].strip())
        start = context.find(prompt, start + 1)
    if choices[target] in shown:
        return "leaked"
    return "same_prompt" if shown else "same_text"


def check_results(results_path: Path, label: str, prefixes: list[str], limit: int | None,
                  split_check: bool) -> dict[str, TaskCounts]:
    """Check one results file and its samples files.

    Raises:
        ValueError: If the run's limit is not the expected one, no task matches, a task is not
            5-shot or (with the split check) draws its examples from another split than it
            evaluates, or a row is malformed.
    """
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results["config"].get("limit") != limit:
        raise ValueError(f"{results_path}: limit {results['config'].get('limit')}, expected {limit}")
    stamp = results_path.stem.removeprefix("results_")
    leaves = sorted(task for task in results["configs"] if prefix_of(task, prefixes))
    if not leaves:
        raise ValueError(f"{results_path}: no leaf tasks with the prefixes {prefixes}")
    counts = {}
    for leaf in leaves:
        config = results["configs"][leaf]
        if results["n-shot"][leaf] != 5:
            raise ValueError(f"{leaf}: {results['n-shot'][leaf]}-shot, expected 5")
        if split_check and config["fewshot_config"]["split"] != config["test_split"]:
            raise ValueError(f"{label} {leaf}: few-shot split {config['fewshot_config']['split']!r} != test split "
                             f"{config['test_split']!r}")
        text_field = TEXT_FIELD[prefix_of(leaf, list(TEXT_FIELD))]
        task = TaskCounts()
        with (results_path.parent / f"samples_{leaf}_{stamp}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                kind = check_row(record, text_field, f"{label} {leaf}")
                if kind == "leaked":
                    LOGGER.error("%s %s doc %s: a few-shot example repeats the item with its correct answer",
                                 label, leaf, record["doc_id"])
                if kind is not None:
                    setattr(task, kind, getattr(task, kind) + 1)
                task.rows += 1
                context = record["arguments"]["gen_args_0"]["arg_0"]
                task.hashes[f"{leaf}/{record['doc_id']}"] = hashlib.sha1(context.encode("utf-8")).hexdigest()
        LOGGER.info("%s %-58s %4d rows: %d leaked, %d same prompt with another answer, %d same text only",
                    label, leaf, task.rows, task.leaked, task.same_prompt, task.same_text)
        counts[leaf] = task
    return counts


def full_results_file(setting_dir: Path) -> Path:
    """The single full (not LIMIT) results file of a setting.

    Raises:
        ValueError: If there is not exactly one.
    """
    files = [path for path in sorted(setting_dir.glob("*/results_*.json"))
             if json.loads(path.read_text(encoding="utf-8"))["config"].get("limit") is None]
    if len(files) != 1:
        raise ValueError(f"{setting_dir}: {len(files)} full results files, expected 1")
    return files[0]


def check_language(results_root: Path, code: str, setting: str, prefixes: list[str], limit: int | None,
                   split_check: bool) -> Counter:
    """Check one language; returns the summed counts over the checked results files.

    Raises:
        FileNotFoundError: If there are no results to check.
        ValueError: If the contexts differ between the checked checkpoints of the full runs.
    """
    size, run = RUNS[code]
    totals: Counter = Counter()
    if limit is not None:
        run_dir = results_root / size / "tests" / f"limit{limit}" / code / run
        files = sorted(run_dir.glob(f"iter_*/{setting}/*/results_*.json"))
        if not files:
            raise FileNotFoundError(f"No {setting} results under {run_dir}")
        checked = [(f"{code} {run} {files[-1].parts[-4]}", files[-1])]
    else:
        checked = []
        for name in (run, run + BASELINE_SUFFIX):
            run_dir = results_root / size / code / name
            iterations = sorted(path.name for path in run_dir.glob("iter_*") if path.name[5:].isdigit())
            if not iterations:
                raise FileNotFoundError(f"No checkpoints under {run_dir}")
            for iteration in dict.fromkeys((iterations[0], iterations[-1])):
                checked.append((f"{code} {name} {iteration}", full_results_file(run_dir / iteration / setting)))
    reference = None
    for label, path in checked:
        counts = check_results(path, label, prefixes, limit, split_check)
        hashes = {key: value for task in counts.values() for key, value in task.hashes.items()}
        if reference is None:
            reference = (label, hashes)
        elif hashes != reference[1]:
            raise ValueError(f"{label}: contexts differ from {reference[0]}")
        for task in counts.values():
            totals.update({"rows": task.rows, "leaked": task.leaked, "same_prompt": task.same_prompt,
                           "same_text": task.same_text})
    if len(checked) > 1:
        LOGGER.info("%s: contexts identical at %s", code, ", ".join(label.split(" ", 1)[1] for label, _ in checked))
    return totals


def main() -> None:
    """Check every selected language and fail if any row leaked."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    prefixes = args.tasks.split(",")
    unknown = [prefix for prefix in prefixes if prefix_of(prefix, list(TEXT_FIELD)) is None]
    if unknown:
        raise ValueError(f"Task prefixes {unknown} do not start with a known family {list(TEXT_FIELD)}")
    totals: Counter = Counter()
    for code in args.languages.split(","):
        if code not in RUNS:
            raise ValueError(f"Unknown language {code!r} (expected one of {list(RUNS)})")
        totals += check_language(args.results_root, code, args.setting, prefixes, args.limit,
                                 not args.skip_split_check)
    scope = f"LIMIT={args.limit} runs" if args.limit is not None else "full runs"
    LOGGER.info("%s, %s: %d rows checked, %d leaked, %d same prompt with another answer, %d same text only",
                args.setting, scope, totals["rows"], totals["leaked"], totals["same_prompt"], totals["same_text"])
    if totals["leaked"]:
        raise SystemExit(f"{totals['leaked']} rows show their own correct answer in a few-shot example")


if __name__ == "__main__":
    main()
