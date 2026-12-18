"""Render the paper's cross-language table of the WO-mix runs as LaTeX.

Optimized minus baseline mix for every task family and language, in percentage points, averaged
over all training checkpoints and/or over the learning-rate cooldown, with an asterisk where the
difference is significant. Every number is read from an export:

- task rows: each language notebook's `<eval dir>/analysis/summary.json`
  (`notebooks/pretraining_evals_<language>.ipynb`, section 9);
- the "Common avg." row: the comparison notebook's `results/evals/pretraining/wo_mix_comparison.json`
  (`notebooks/pretraining_evals_comparison.ipynb`, section 5).

Rerun those notebooks first. The script refuses exports that disagree with each other or with the task
registry (`notebooks/pretraining_evals.py`), and checks that each task's p-value is Holm-corrected over
its language's tasks in that period, as the caption says.

With both periods the table spans both columns of the page (`table*`); with one it fits a column.

Usage, from the repository root:
    python scripts/model_evaluation/render_cross_language_table.py --output docs/paper/cross_language_table.tex
    python scripts/model_evaluation/render_cross_language_table.py --periods cooldown \\
        --output docs/paper/cross_language_table_cooldown.tex
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

LOGGER = logging.getLogger("render_cross_language_table")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "notebooks"))

from pretraining_evals import ANSWER_FORMATS, FAMILIES, LANGUAGES, TASK_GROUPS, holm  # noqa: E402  (needs the path above)

ALPHA = 0.05
COMPARISON_EXPORT = REPO / "results" / "evals" / "pretraining" / "wo_mix_comparison.json"
PERIOD_TITLES = {"all": "All checkpoints", "cooldown": "Cooldown"}
ABBREVIATIONS = {"deu": "DE", "spa": "ES", "hun": "HU", "fin": "FI", "eus": "EU"}
# Model sizes as the paper gives them, counting the tied embedding (0.4B-WO-mix: 708.9M parameters,
# 0.1B-WO-mix: 205.5M). The experiment names count parameters without embeddings (440.5M and 71.3M).
PAPER_MODEL_SIZES = {"0.4B-WO-mix": "0.7B", "0.1B-WO-mix": "0.2B"}
# MMLU and INCLUDE are used only in their answer-text (cloze) versions; the caption says so.
ROW_LABELS = {"MMLU (cloze)": "MMLU", "INCLUDE (cloze)": "INCLUDE"}
LETTER_MARK = r"$^\dagger$"
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", default=",".join(LANGUAGES),
                        help="Comma-separated language codes, in column order (default: %(default)s)")
    parser.add_argument("--periods", default="all,cooldown",
                        help="Comma-separated periods out of 'all' and 'cooldown' (default: %(default)s)")
    parser.add_argument("--label", default="tab:significance-cooldown-all", help="LaTeX label (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True, help="LaTeX file to write")
    return parser.parse_args()


def number_word(n: int) -> str:
    """A count as a word ("five"), for captions.

    Raises:
        ValueError: If the count has no word in `NUMBER_WORDS`.
    """
    if n not in NUMBER_WORDS:
        raise ValueError(f"no word for {n}; extend NUMBER_WORDS")
    return NUMBER_WORDS[n]


def join_words(items: list[str]) -> str:
    """Join items as prose: "A", "A and B", "A, B and C"."""
    if not items:
        raise ValueError("nothing to join")
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def load_summary(code: str) -> dict:
    """One language notebook's export, checked against the task registry and the Holm correction.

    Raises:
        ValueError: If the exported tasks or setup differ from the registry, a family has two tasks,
            or an exported Holm p-value does not match Holm over the language's tasks in its period.
    """
    language = LANGUAGES[code]
    path = language.eval_dir(REPO) / "analysis" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    registry = [(t.family, t.label, t.name, t.metric, t.setting) for t in language.tasks]
    exported = [(t["family"], t["label"], t["name"], t["metric"], t["setting"]) for t in summary["tasks"]]
    if registry != exported:
        raise ValueError(f"{path}: tasks differ from pretraining_evals.LANGUAGES; rerun the {language.name} notebook")
    if summary["experiment"] != language.experiment or summary["checkpoints"][-1] != language.final_checkpoint:
        raise ValueError(f"{path}: experiment or final checkpoint differs from the registry")
    families = [t["family"] for t in summary["tasks"]]
    if len(set(families)) != len(families):
        raise ValueError(f"{path}: two tasks in one family; the table has one row per family")
    for period in PERIOD_TITLES:
        expected = holm([t[period]["p"] for t in summary["tasks"]])
        exported_holm = [t[period]["p_holm"] for t in summary["tasks"]]
        if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(expected, exported_holm)):
            raise ValueError(f"{path}: p_holm ({period}) is not Holm over the language's tasks; the caption would be wrong")
    LOGGER.info("%s: %d tasks, written %s", language.name, len(families), summary["written"])
    return summary


def load_comparison(summaries: dict[str, dict]) -> dict:
    """The comparison notebook's export, checked against the language exports.

    Raises:
        ValueError: If it was computed from other language exports, misses a requested language, or its
            common families are not the answer-text families evaluated in all of its languages.
    """
    comparison = json.loads(COMPARISON_EXPORT.read_text(encoding="utf-8"))
    missing = set(summaries) - set(comparison["languages"])
    if missing:
        raise ValueError(f"{COMPARISON_EXPORT}: no common average for {sorted(missing)}")
    for code, summary in summaries.items():
        if comparison["summaries_written"][code] != summary["written"]:
            raise ValueError(f"{COMPARISON_EXPORT} was computed from the {LANGUAGES[code].name} export written "
                             f"{comparison['summaries_written'][code]}, but the current one was written "
                             f"{summary['written']}; rerun pretraining_evals_comparison.ipynb")
    expected = [f for f in FAMILIES if ANSWER_FORMATS[f] != "letter"
                and all(any(t.family == f for t in LANGUAGES[code].tasks) for code in comparison["languages"])]
    if comparison["common_families"] != expected:
        raise ValueError(f"{COMPARISON_EXPORT}: common families {comparison['common_families']}, expected {expected}")
    return comparison


def cell(delta: float, significant: bool) -> str:
    """A difference (fraction) in percentage points as LaTeX math, with an asterisk if significant.

    Phantoms keep the digits aligned in right-aligned columns.
    """
    text = f"{100 * delta:+.1f}"
    if text in ("+0.0", "-0.0"):
        text = r"\phantom{+}0.0"
    mark = r"\ast" if significant else r"\phantom{\ast}"
    return f"${text}{mark}$"


def size_groups(codes: list[str], summaries: dict[str, dict]) -> list[tuple[str, int]]:
    """Runs of adjacent languages with the same model size, as (paper size, number of languages)."""
    groups: list[tuple[str, int]] = []
    for code in codes:
        experiment = summaries[code]["experiment"]
        if experiment not in PAPER_MODEL_SIZES:
            raise ValueError(f"no paper model size for {experiment}; extend PAPER_MODEL_SIZES")
        size = PAPER_MODEL_SIZES[experiment]
        if groups and groups[-1][0] == size:
            groups[-1] = (size, groups[-1][1] + 1)
        else:
            groups.append((size, 1))
    return groups


def header(codes: list[str], periods: list[str], summaries: dict[str, dict]) -> list[str]:
    """Header rows: period (with two periods), model size, language and training tokens."""
    n = len(codes)
    lines = []
    if len(periods) > 1:
        lines.append("    & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{PERIOD_TITLES[p]}}}" for p in periods) + r" \\")
        lines.append("    " + " ".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(periods))))
    sizes, rules, column = [], [], 2
    for _ in periods:
        for size, width in size_groups(codes, summaries):
            sizes.append(rf"\multicolumn{{{width}}}{{c}}{{{size}}}")
            rules.append(rf"\cmidrule(lr){{{column}-{column + width - 1}}}")
            column += width
    lines.append("    Model size & " + " & ".join(sizes) + r" \\")
    lines.append("    " + " ".join(rules))
    lines.append("    Language & " + " & ".join(ABBREVIATIONS[c] for c in codes * len(periods)) + r" \\")
    tokens = [f"{summaries[c]['train_tokens'] / 1e9:g}B" for c in codes]
    lines.append("    Training tokens & " + " & ".join(tokens * len(periods)) + r" \\")
    return lines


def variant_note(codes: list[str], summaries: dict[str, dict], families: list[str]) -> str:
    """Caption sentence naming the benchmark versions whose name differs from the row label."""
    parts = []
    for family in families:
        row = ROW_LABELS.get(family, family)
        by_label: dict[str, list[str]] = {}
        for code in codes:
            for task in summaries[code]["tasks"]:
                label = task["label"].removesuffix(" (cloze)")
                if task["family"] == family and label != row:
                    by_label.setdefault(label, []).append(ABBREVIATIONS[code])
        if by_label:
            parts.append(f"{row} is " + " and ".join(f"{label} in {join_words(langs)}"
                                                    for label, langs in by_label.items()))
    return (" " + "; ".join(parts) + ".") if parts else ""


def checkpoint_note(codes: list[str], summaries: dict[str, dict]) -> str:
    """Caption text with the number of checkpoints and cooldown checkpoints per language."""
    by_counts: dict[tuple[int, int], list[str]] = {}
    for code in codes:
        summary = summaries[code]
        cooldown = [c for c in summary["checkpoints"] if int(c.removeprefix("iter_")) >= summary["cooldown_start"]]
        by_counts.setdefault((len(summary["checkpoints"]), len(cooldown)), []).append(ABBREVIATIONS[code])
    return "; ".join(f"{join_words(langs)}: {total} checkpoints, {cooldown} in the cooldown"
                     for (total, cooldown), langs in by_counts.items())


def render(codes: list[str], periods: list[str], label: str, summaries: dict[str, dict], comparison: dict) -> str:
    """The table as LaTeX."""
    tasks = {code: {t["family"]: t for t in summaries[code]["tasks"]} for code in codes}
    n_columns = 1 + len(codes) * len(periods)
    body, shown = [], []
    for group, group_families in TASK_GROUPS.items():
        families = [f for f in group_families if any(f in tasks[code] for code in codes)]
        if not families:
            continue
        body += [r"    \midrule", rf"    \multicolumn{{{n_columns}}}{{l}}{{\emph{{{group}}}}} \\"]
        for family in families:
            shown.append(family)
            name = ROW_LABELS.get(family, family) + (LETTER_MARK if ANSWER_FORMATS[family] == "letter" else "")
            cells = []
            for period in periods:
                for code in codes:
                    task = tasks[code].get(family)
                    cells.append("--" if task is None else
                                 cell(task[period]["delta"], task[period]["p_holm"] < ALPHA))
            body.append(f"    {name} & " + " & ".join(cells) + r" \\")
    unshown = {t["family"] for code in codes for t in summaries[code]["tasks"]} - set(shown)
    if unshown:
        raise ValueError(f"families {sorted(unshown)} are in no TASK_GROUPS group, so the table would drop them")
    common = comparison["common_average"]
    average = [cell(common[code][period]["delta"], common[code][period]["p"] < ALPHA)
               for period in periods for code in codes]
    body += [r"    \midrule", "    Common avg. & " + " & ".join(average) + r" \\"]

    common_names = join_words([ROW_LABELS.get(f, f) for f in comparison["common_families"]])
    letter_families = [ROW_LABELS.get(f, f) for f in shown if ANSWER_FORMATS[f] == "letter"]
    cloze_families = [ROW_LABELS[f] for f in shown if f in ROW_LABELS]
    if len(periods) == 2:
        opening = (r"Optimized minus baseline mix, in percentage points, averaged over all training checkpoints or "
                   r"over the checkpoints of the learning-rate cooldown (" + checkpoint_note(codes, summaries) + ").")
    elif periods == ["cooldown"]:
        opening = "Optimized minus baseline mix during the learning-rate cooldown, in percentage points."
    else:
        opening = "Optimized minus baseline mix, in percentage points, averaged over all training checkpoints."
    caption = (
        opening
        + (f" {join_words(cloze_families)} {'is' if len(cloze_families) == 1 else 'are'} scored on the answer "
           f"text (cloze)." if cloze_families else "")
        + variant_note(codes, summaries, shown)
        + " --: no such benchmark in that language."
        + (f" {LETTER_MARK}{join_words(letter_families)} is answered with a letter; at this model size that mostly "
           r"measures a preference among the answer letters." if letter_families else "")
        + f" Common avg.: the {number_word(len(comparison['common_families']))} answer-text tasks evaluated in every "
          f"language ({common_names}), each difference rescaled as $\\Delta/(1-\\text{{chance}})$, then averaged with "
          r"equal weight. $\ast$Statistically significant ($p < 0.05$, paired sign-flip permutation test), "
          r"Holm-corrected over each language's tasks in each period; Common avg.\ is one uncorrected test per "
          r"language and period."
    )
    environment = "table*" if len(periods) > 1 else "table"
    lines = [
        rf"\begin{{{environment}}}[{'!t' if len(periods) > 1 else '!htbp'}]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{3.5pt}",
        rf"  \begin{{tabular}}{{l{'r' * (n_columns - 1)}}}",
        r"    \toprule",
        *header(codes, periods, summaries),
        *body,
        r"    \bottomrule",
        r"  \end{tabular}",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        rf"\end{{{environment}}}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Read the exports and write the table."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    codes = args.languages.split(",")
    unknown = [c for c in codes if c not in LANGUAGES or c not in ABBREVIATIONS]
    if unknown:
        raise ValueError(f"unknown languages {unknown}; expected codes in both LANGUAGES and ABBREVIATIONS")
    periods = args.periods.split(",")
    if not periods or any(p not in PERIOD_TITLES for p in periods) or len(set(periods)) != len(periods):
        raise ValueError(f"--periods must name distinct periods out of {list(PERIOD_TITLES)}, got {args.periods!r}")
    summaries = {code: load_summary(code) for code in codes}
    comparison = load_comparison(summaries)
    table = render(codes, periods, args.label, summaries, comparison)
    sources = "\n".join(f"%   {LANGUAGES[c].eval_dir(REPO).relative_to(REPO)}/analysis/summary.json, written "
                        f"{summaries[c]['written']}" for c in codes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "% Generated by scripts/model_evaluation/render_cross_language_table.py; regenerate, do not edit.\n"
        "% Needs booktabs (and amsmath for \\text). Inputs:\n"
        f"%   {COMPARISON_EXPORT.relative_to(REPO)}\n{sources}\n\n" + table + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
