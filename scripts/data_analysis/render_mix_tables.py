"""Render LaTeX tables of label shares, corpus -> optimized mix, from the mixture builder's reports.

Three floats in one file: the main table (tab:mix-shares: the TOP labels whose share
changes most, plus EXTRA) and one table per label type with every label
(tab:mix-shares-topic, tab:mix-shares-format). Shares come from
results/mixtures/<mix>.json (shares[kind][label]["natural" | "selected"]) of the
optimized mixes in MIXES. Labels are shown under their display names (label_display:
"Bad example" as "Incoherent").

Usage: python scripts/data_analysis/render_mix_tables.py --mixtures results/mixtures --output docs/paper/mix_tables.tex
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from label_display import display_label

LOGGER = logging.getLogger(__name__)

MIXES = {   # trained optimized mixes (the reports with a .tokens.json), in the paper's column order
    "DE": "hplt-4.0-clean/deu_Latn/both",
    "ES": "hplt-4.0-clean/spa_Latn/both",
    "HU": "hplt-4.0-clean/hun_Latn/both-100B-e6",
    "FI": "hplt-4.0-clean/fin_Latn/both-50B-e6",
    "EU": "hplt-4.0-clean-noisy/eus_Latn/both-2B-e6",
}
TOP = 15
EXTRA = [("format", "Creative Writing")]   # added to the main table for the narrative-text explanation
KINDS = ("topic", "format")


def share(value: float) -> str:
    """A share as printed: 0 only when exactly zero, '<0.1' when below 0.05%."""
    if value < 0:
        raise ValueError(f"Negative share {value}")
    if value == 0:
        return "0"
    if 100 * value < 0.05:
        return "$<$0.1"
    return f"{100 * value:.1f}"


def signed(value: float) -> str:
    """A signed change in percentage points, with a proper minus sign."""
    text = f"{value:+.1f}"
    return f"${text}$" if text not in ("+0.0", "-0.0") else "$0.0$"


def load(mixtures: Path) -> dict[str, dict]:
    """Read the reports and check that every language has the same labels and shares that sum to 1."""
    reports = {code: json.loads((mixtures / f"{mix}.json").read_text(encoding="utf-8")) for code, mix in MIXES.items()}
    first = next(iter(reports.values()))
    for code, report in reports.items():
        for kind in KINDS:
            if list(report["shares"][kind]) != list(first["shares"][kind]):
                raise ValueError(f"{code}: {kind} labels differ from {next(iter(reports))}")
            for column in ("natural", "selected"):
                total = sum(v[column] for v in report["shares"][kind].values())
                if abs(total - 1) > 1e-6:
                    raise ValueError(f"{code} {kind} {column} shares sum to {total}")
    return reports


def row(reports: dict[str, dict], kind: str, label: str) -> tuple[list[str], float]:
    """Cells corpus & mix for every language, and the mean change in percentage points."""
    cells, changes = [], []
    for report in reports.values():
        value = report["shares"][kind][label]
        cells += [share(value["natural"]), share(value["selected"])]
        changes.append(100 * (value["selected"] - value["natural"]))
    return cells, float(np.mean(changes))


def escape(label: str) -> str:
    """A stored label name as printed: its display name, with LaTeX's special & escaped."""
    return display_label(label).replace("&", r"\&")


def header(with_type: bool) -> list[str]:
    """Header rows: label (and type) columns, a corpus -> mix column pair per language, Avg."""
    languages = " & ".join(rf"\multicolumn{{2}}{{c}}{{{code}}}" for code in MIXES)
    return [r"    \toprule",
            ("    Label & Type & " if with_type else "    Label & ") + languages + r" & Avg. \\",
            r"    \midrule"]


def main_table(reports: dict[str, dict]) -> tuple[str, list[str]]:
    """The TOP labels by mean absolute change, plus EXTRA, grouped by the sign of the mean change."""
    entries = []
    for kind in KINDS:
        for label in reports["DE"]["shares"][kind]:
            changes = [100 * (r["shares"][kind][label]["selected"] - r["shares"][kind][label]["natural"])
                       for r in reports.values()]
            entries.append((float(np.mean(np.abs(changes))), kind, label))
    entries.sort(reverse=True)
    chosen = [(kind, label) for _, kind, label in entries[:TOP]]
    cutoff = (entries[TOP - 1][0], entries[TOP][0])
    for extra in EXTRA:
        if extra in chosen:
            raise ValueError(f"{extra} is already among the top {TOP}")
    rows = {"up": [], "down": []}
    exceptions = []   # (label, language, change) where a language moves against the row's mean change
    for kind, label in chosen + EXTRA:
        cells, mean = row(reports, kind, label)
        for code, report in reports.items():
            change = 100 * (report["shares"][kind][label]["selected"] - report["shares"][kind][label]["natural"])
            if change * mean < 0:
                exceptions.append((label, code, change))
        mark = r"$^{\dagger}$" if (kind, label) in EXTRA else ""
        rows["up" if mean > 0 else "down"].append(
            (abs(mean), f"    {escape(label)}{mark} & {kind} & " + " & ".join(cells) + f" & {signed(mean)} \\\\"))
    # 3pt instead of 4pt: with the Type column the table is otherwise about as wide as ACL's 16 cm text width.
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{ll*{5}{r@{\,$\to$\,}l}r}", *header(with_type=True)]
    for key, title in (("up", "Larger in the optimized mix"), ("down", "Smaller in the optimized mix")):
        lines.append(rf"    \multicolumn{{13}}{{l}}{{\emph{{{title}}}}} \\")
        lines += [text for _, text in sorted(rows[key], key=lambda item: -item[0])]
    exceptions.sort(key=lambda item: -abs(item[2]))
    against = ", ".join(f"{escape(label)} in {code} ({signed(change)})" for label, code, change in exceptions)
    ratios = [r["shares"]["format"]["Creative Writing"]["natural"] / r["shares"]["format"]["Creative Writing"]["selected"]
              for r in reports.values()]
    changes = [abs(100 * (r["shares"]["format"]["Creative Writing"]["selected"]
                          - r["shares"]["format"]["Creative Writing"]["natural"])) for r in reports.values()]
    lines += [r"    \bottomrule", r"  \end{tabular}",
              r"  \caption{Share of the training text (\%) with each label in the corpus, i.e.\ the baseline's natural "
              rf"distribution, $\to$ in the optimized mix, for the {TOP} labels whose share changes most (mean absolute "
              r"change over the five languages), plus Creative Writing$^{\dagger}$. Avg.: mean change in percentage "
              rf"points; rows are grouped by its sign and sorted by its size. Against the row's direction: {against}. "
              r"Labels are from our classifiers on HPLT 4 clean (Basque: clean and noisy); mix shares "
              r"count a repeated document each time it is used. $^{\dagger}$Added because the narrative-text "
              rf"explanation rests on fiction, i.e.\ this label and Literature: it changes by only {min(changes):.1f}--"
              rf"{max(changes):.1f} points but shrinks {min(ratios):.0f}--{max(ratios):.0f}-fold. All labels are in "
              r"Tables~\ref{tab:mix-shares-topic} and~\ref{tab:mix-shares-format}.}",
              r"  \label{tab:mix-shares}", r"\end{table*}"]
    notes = [f"cutoff: rank {TOP} mean |change| {cutoff[0]:.3f} pp, rank {TOP + 1} {cutoff[1]:.3f} pp",
             f"Creative Writing ratios {', '.join(f'{x:.2f}' for x in ratios)}"]
    return "\n".join(lines), notes


def full_table(reports: dict[str, dict], kind: str) -> str:
    """Every label of one kind, in the reports' label order."""
    lines = [r"\begin{table*}[t]", r"  \centering", r"  \small", r"  \setlength{\tabcolsep}{4pt}",
             r"  \begin{tabular}{l*{5}{r@{\,$\to$\,}l}r}", *header(with_type=False)]
    for label in reports["DE"]["shares"][kind]:
        cells, mean = row(reports, kind, label)
        lines.append(f"    {escape(label)} & " + " & ".join(cells) + f" & {signed(mean)} \\\\")
    incoherent = display_label("Bad example")
    special = (f"{incoherent} is removed and Other kept at its natural share."
               if kind == "topic" else
               f"{incoherent} is removed, Other kept at its natural share, and Spam / Ads and User Review cut to "
               "under 0.05\\%.")
    lines += [r"    \bottomrule", r"  \end{tabular}",
              rf"  \caption{{All {kind} labels: share of the training text (\%) in the corpus, i.e.\ the baseline's "
              r"natural distribution, $\to$ in the optimized mix, and the mean change in percentage points over the "
              rf"five languages (Avg.). {special} $<$0.1: below 0.05\% but not zero. Shares are from the mixture "
              r"builder's reports, with labels from our classifiers on HPLT 4 clean (Basque: clean and noisy).}",
              rf"  \label{{tab:mix-shares-{kind}}}", r"\end{table*}"]
    return "\n".join(lines)


def main() -> None:
    """Write the main table and the two full tables to one .tex file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixtures", type=Path, required=True, help="results/mixtures directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reports = load(args.mixtures)
    table, notes = main_table(reports)
    args.output.write_text("\n\n".join([table, full_table(reports, "topic"), full_table(reports, "format")]) + "\n",
                           encoding="utf-8")
    for note in notes:
        LOGGER.info(note)
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
