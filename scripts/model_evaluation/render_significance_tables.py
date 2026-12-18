"""Render the per-language significance tables of the WO-mix runs as LaTeX, for the paper.

One table per language: optimized minus baseline mix in percentage points, averaged over all
training checkpoints and over the learning-rate cooldown, with the Holm-corrected sign-flip p of
each task and the p of the average above chance. Every number is read from the language notebook's
export, `<eval dir>/analysis/summary.json` (`notebooks/pretraining_evals_<language>.ipynb`,
section 9), so rerun those notebooks first.

Rows: significant gains (whole run, by Δ), then significant costs (by size of Δ), then the tasks
without a significant whole-run difference (in the order of `FAMILIES`), then the average above
chance. Bold (`\\sig{}`, defined in the paper) marks p < 0.05.

Usage, from the repository root:
    python scripts/model_evaluation/render_significance_tables.py --output docs/paper/significance_tables.tex
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

LOGGER = logging.getLogger("render_significance_tables")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "notebooks"))

from pretraining_evals import ANSWER_FORMATS, FAMILIES, LANGUAGES  # noqa: E402  (needs the path above)

ALPHA = 0.05
PERIODS = ("all", "cooldown")
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                10: "ten", 11: "eleven", 12: "twelve"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", default=",".join(LANGUAGES),
                        help="Comma-separated language codes, in table order (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True, help="LaTeX file to write")
    return parser.parse_args()


def number_word(n: int) -> str:
    """A count as a word ("nine"), for captions.

    Raises:
        ValueError: If the count has no word in `NUMBER_WORDS`.
    """
    if n not in NUMBER_WORDS:
        raise ValueError(f"no word for {n}; extend NUMBER_WORDS")
    return NUMBER_WORDS[n]


def p_text(p: float, at_floor: bool, floor_bound: float) -> str:
    """A p-value as LaTeX math, bold (\\sig) below ALPHA.

    Args:
        p: The p-value (Holm-corrected for tasks).
        at_floor: True when no sign flip reached the observed statistic, so `p` is only an upper bound.
        floor_bound: Upper bound to print for p at the floor (e.g. 1e-4 for "<10^{-4}"); must exceed p.

    Returns:
        E.g. "\\sig{<10^{-4}}", "\\sig{3 \\times 10^{-5}}", "\\sig{0.033}" or "$0.17$".

    Raises:
        ValueError: If a p at the floor is not below `floor_bound`, or the rounded value would read
            as significant (or not) against the bold.
    """
    if at_floor:
        if p >= floor_bound:
            raise ValueError(f"p = {p} at the floor is not below {floor_bound}")
        exponent = round(math.log10(floor_bound))
        text = f"<10^{{{exponent}}}"
    elif p < 1e-4:
        exponent = math.floor(math.log10(p))
        mantissa = round(p / 10.0 ** exponent)
        if mantissa == 10:
            mantissa, exponent = 1, exponent + 1
        text = f"{mantissa} \\times 10^{{{exponent}}}"
    elif p < 0.001:
        text = f"{p:.4f}"
    elif p < 0.1:
        text = f"{p:.3f}"
    else:
        text = f"{p:.2f}"
    significant = p < ALPHA
    if not at_floor and p >= 1e-4 and (float(text) < ALPHA) != significant:
        raise ValueError(f"p = {p} prints as {text}, which disagrees with the bold rule (p < {ALPHA})")
    return f"\\sig{{{text}}}" if significant else f"${text}$"


def delta_text(delta: float) -> str:
    """A difference (fraction) in percentage points with sign, as LaTeX math."""
    value = 100 * delta
    text = f"{value:+.1f}"
    if text in ("+0.0", "-0.0"):
        text = "0.0"
    return f"${text}$"


def ordered_tasks(tasks: list[dict]) -> list[dict]:
    """Significant whole-run gains (largest first), significant costs (largest first), then the rest."""
    gains = sorted((t for t in tasks if t["all"]["p_holm"] < ALPHA and t["all"]["delta"] > 0),
                   key=lambda t: -t["all"]["delta"])
    costs = sorted((t for t in tasks if t["all"]["p_holm"] < ALPHA and t["all"]["delta"] < 0),
                   key=lambda t: t["all"]["delta"])
    rest = sorted((t for t in tasks if t["all"]["p_holm"] >= ALPHA), key=lambda t: list(FAMILIES).index(t["family"]))
    if len(gains) + len(costs) + len(rest) != len(tasks):
        raise ValueError("a task with a significant zero difference cannot be placed")
    return gains + costs + rest


def render_table(summary: dict) -> str:
    """One language's table as LaTeX."""
    tasks = summary["tasks"]
    n_tasks = len(tasks)
    n_flips = summary["n_flips"]
    # p at the floor: (0 + 1) / (n_flips + 1), times the Holm factor (at most the number of tasks).
    task_floor, average_floor = 10.0 ** -4, 10.0 ** -4
    if n_tasks / (n_flips + 1) >= task_floor or 1 / (n_flips + 1) >= average_floor:
        raise ValueError(f"{summary['language_name']}: {n_flips} flips cannot support p < 1e-4")
    letter = [t["label"] for t in tasks if ANSWER_FORMATS[t["family"]] == "letter"]
    expected = [t["label"] for t in tasks if t["label"] not in letter]
    if summary["average_tasks"] != expected:
        raise ValueError(f"{summary['language_name']}: the average covers {summary['average_tasks']}, "
                         f"expected the answer-text tasks {expected}")
    n_average = len(expected)
    cooldown = [c for c in summary["checkpoints"] if int(c.removeprefix("iter_")) >= summary["cooldown_start"]]

    rows = []
    for task in ordered_tasks(tasks):
        cells = [task["label"]]
        for period in PERIODS:
            entry = task[period]
            cells += [delta_text(entry["delta"]), p_text(entry["p_holm"], entry["p_at_floor"], task_floor)]
        rows.append("    " + " & ".join(cells) + r" \\")
    average = summary["average_above_chance"]
    cells = ["Avg. above chance"]
    for period in PERIODS:
        cells += [delta_text(average[period]["delta"]),
                  p_text(average[period]["p"], average[period]["p_at_floor"], average_floor)]
    average_row = "    " + " & ".join(cells) + r" \\"

    name = summary["language_name"]
    # Benchmarks that were also run with letter answers; only their cloze versions are used.
    cloze = [family.removesuffix(" (cloze)") for family in ("MMLU (cloze)", "INCLUDE (cloze)")
             if any(t["family"] == family for t in tasks)]
    cloze_note = (f" {' and '.join(cloze)} {'is' if len(cloze) == 1 else 'are'} scored on the answer text (cloze)."
                  if cloze else "")
    if letter:
        excluded = f"all but {', '.join(letter)}, whose answer is given as a letter"
    else:
        excluded = "all tasks"
    caption = (f"Optimized minus baseline mix ({name}), in percentage points, averaged over all "
               f"{len(summary['checkpoints'])} training checkpoints or over the {len(cooldown)} checkpoints of the "
               f"learning-rate cooldown. $p$: paired sign-flip permutation test, Holm-corrected for the "
               f"{number_word(n_tasks)} tasks; bold values are significant ($p < 0.05$). The average above chance "
               f"covers the {number_word(n_average)} answer-text tasks ({excluded}); it is one test per period, so "
               f"its $p$ is not corrected.{cloze_note}")
    lines = [
        r"\begin{table}[!htbp]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{lrrrr}",
        r"    \toprule",
        rf"    \textbf{{{name}}} & \multicolumn{{2}}{{c}}{{All ckpts.}} & \multicolumn{{2}}{{c}}{{Cooldown}} \\",
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"    Task & $\Delta$ & $p$ & $\Delta$ & $p$ \\",
        r"    \midrule",
        *rows,
        r"    \midrule",
        average_row,
        r"    \bottomrule",
        r"  \end{tabular}",
        f"  \\caption{{{caption}}}",
        f"  \\label{{tab:significance-{summary['language']}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    """Render the tables of the requested languages into one file."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tables = []
    for code in args.languages.split(","):
        if code not in LANGUAGES:
            raise ValueError(f"unknown language {code!r}; expected one of {sorted(LANGUAGES)}")
        language = LANGUAGES[code]
        path = language.eval_dir(REPO) / "analysis" / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        exported = [t["name"] for t in summary["tasks"]]
        registered = [t.name for t in language.tasks]
        if exported != registered:
            raise ValueError(f"{path}: tasks {exported} differ from the registry {registered}; rerun the notebook")
        tables.append(f"% {language.name}: from {path.relative_to(REPO)}, written {summary['written']}\n"
                      + render_table(summary))
        LOGGER.info("%s: %d tasks", language.name, len(summary["tasks"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("% Generated by scripts/model_evaluation/render_significance_tables.py; regenerate, do not edit.\n"
                           "% Needs booktabs and the paper's \\sig macro, which enters math mode itself,\n"
                           "% e.g. \\newcommand{\\sig}[1]{$\\boldsymbol{#1}$}.\n\n"
                           + "\n\n".join(tables) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
