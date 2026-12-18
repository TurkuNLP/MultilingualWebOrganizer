"""Render the topic and format label tables (name and definition in the prompt, classifier label) as LaTeX.

Names and definitions come from scripts/data_processing/{topics,formats}.yaml, exactly as the
labelling prompt shows them (one line per label: "letter: name - definition"). The classifier
labels are the files' short names, checked against the id2label of the final classifiers
(results/models/<kind>/hplt-finetune/mmbert-<kind>-1/checkpoint-428174/config.json), in the same
order; "Bad example" is shown under its display name.

The topic table is one float; the format table, whose definitions are longer, is split into two
floats so that each fits on a page.

Usage: python scripts/data_analysis/render_label_tables.py --repo . --output docs/paper/label_definitions_table.tex
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import yaml

from label_display import DISPLAY_NAMES   # display-only rename (user decision 2026-12-17)

LOGGER = logging.getLogger(__name__)
CHECKPOINT = "checkpoint-428174"
PARTS = {"topic": 1, "format": 2}               # floats per table


def tex(text: str) -> str:
    """Escape LaTeX specials and turn straight quotes into opening/closing quotes.

    Raises:
        ValueError: If the text contains a LaTeX special other than ``&`` or a non-ASCII character.
    """
    if re.search(r"[%$#_{}~^\\]", text) or not text.isascii():
        raise ValueError(f"Unexpected character in {text!r}")
    text = text.replace("&", "\\&")
    text = re.sub(r'(^|(?<=[\s(]))"', "``", text)           # opening double quote
    text = text.replace('"', "''")                           # closing double quote
    text = re.sub(r"(^|(?<=[\s(]))'", "`", text)             # opening single quote; in-word ' stays
    return text


def load_rows(kind: str, repo: Path) -> list[str]:
    """Table rows of one label kind, checked against the classifier's labels.

    Raises:
        ValueError: If the classifier's labels differ from the short names, or a definition is not
            a single line with single spaces (the table must show it exactly as the prompt did).
    """
    labels = yaml.safe_load((repo / "scripts/data_processing" / f"{kind}s.yaml").read_text(encoding="utf-8"))
    config_path = repo / "results/models" / kind / "hplt-finetune" / f"mmbert-{kind}-1" / CHECKPOINT / "config.json"
    id2label = json.loads(config_path.read_text(encoding="utf-8"))["id2label"]
    classifier = [id2label[str(i)] for i in range(len(id2label))]
    if classifier != [label["short_name"] for label in labels]:
        raise ValueError(f"{kind}: classifier labels {classifier} differ from the short names in {kind}s.yaml")
    rows = []
    for label in labels:
        definition = label["definition"]
        if definition != " ".join(definition.split()):
            raise ValueError(f"{label['id']}: definition is not a single line with single spaces")
        shown = DISPLAY_NAMES.get(label["short_name"], label["short_name"])
        marker = "$^\\dagger$" if label["short_name"] in DISPLAY_NAMES else ""
        rows.append(f"{tex(label['name'])} & {tex(shown)}{marker} & {tex(definition)} \\\\")
    LOGGER.info("%s: %d labels, classifier labels match %s", kind, len(rows), config_path.relative_to(repo))
    return rows


def caption(kind: str) -> str:
    """Caption of the first float of a table."""
    return (f"The {kind} labels. The first and last columns give the name and definition with which each "
            f"label was listed in the labelling prompt (Appendix~\\ref{{app:labelling-prompt}}), as ``letter: "
            f"name - definition''; the middle column gives the label used by the classifier and in this paper. "
            f"The first 24 categories are WebOrganizer's; \\emph{{Other}} and \\emph{{Bad example}} were added. "
            f"$^\\dagger$Shown to the labeller as \\emph{{Bad example}}.")


def tables(kind: str, repo: Path) -> list[str]:
    """The table* floats of one label kind."""
    rows = load_rows(kind, repo)
    size = -(-len(rows) // PARTS[kind])
    out = []
    for part in range(PARTS[kind]):
        chunk = rows[part * size:(part + 1) * size]
        if part == 0:
            cap, label = caption(kind), f"tab:{kind}-labels"
        else:
            cap = f"The {kind} labels (continued from Table~\\ref{{tab:{kind}-labels}})."
            label = f"tab:{kind}-labels-{part + 1}"
        out.append(
            "\\begin{table*}[tp]\n\\centering\\footnotesize\n"
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{3.1cm} "
            ">{\\raggedright\\arraybackslash}p{2.2cm} >{\\raggedright\\arraybackslash}X@{}}\n\\toprule\n"
            "Name in the prompt & Classifier label & Definition in the prompt \\\\\n\\midrule\n"
            + "\n\\addlinespace[2pt]\n".join(chunk)
            + "\n\\bottomrule\n\\end{tabularx}\n"
            f"\\caption{{{cap}}}\n\\label{{{label}}}\n\\end{{table*}}"
        )
    return out


def main() -> None:
    """Write all tables to one file."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True, help="Repository root.")
    parser.add_argument("--output", type=Path, required=True, help="LaTeX file to write.")
    args = parser.parse_args()
    header = ("% Topic and format labels: names and definitions as in the labelling prompt\n"
              "% (scripts/data_processing/{topics,formats}.yaml) and the final classifiers' labels\n"
              "% (config.json id2label). Generated; needs \\usepackage{booktabs,tabularx}.\n\n")
    floats = [table for kind in ("topic", "format") for table in tables(kind, args.repo)]
    args.output.write_text(header + "\n\n".join(floats) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d floats to %s", len(floats), args.output)


if __name__ == "__main__":
    main()
