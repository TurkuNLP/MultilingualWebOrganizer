"""Merge the label proportions of one language from several HPLT collections.

``label_proportions.py`` counts one collection of one language (e.g. HPLT 4.0 clean). For a
language whose training corpus spans several collections (e.g. Basque, clean and noisy),
this adds their document and character counts, in total, per label and per topic x format
pair, into one file that ``compute_mixture.py`` can read as the proportions of the combined
corpus. The mixture's selection probabilities then hold for every collection, so each
collection's files can be selected with the same mixture.

The merged file has the inputs' ``labels`` and ``total`` (the parts ``compute_mixture.py``
reads), plus the input files and each input's totals. It has no ``files`` or
``pair_proportions``, which belong to one collection's directory.

Stops with an error if the inputs have different labels or are not consistent internally
(pair counts that do not add up to the total).

Example::

    python scripts/data_analysis/merge_label_proportions.py \\
        --inputs results/statistics/classifier_label_proportions/hplt-4.0-clean/eus_Latn.json \\
                 results/statistics/classifier_label_proportions/hplt-4.0-noisy/eus_Latn.json \\
        --output results/statistics/classifier_label_proportions/hplt-4.0-clean-noisy/eus_Latn.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

KINDS = ("topic", "format")
QUANTITIES = ("documents", "characters")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Arguments to parse, ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help="JSON outputs of label_proportions.py, one per collection")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write the merged proportions to")
    return parser.parse_args(argv)


def check_totals(path: Path, total: dict[str, Any]) -> None:
    """Check that an input's label and pair counts add up to its totals.

    Args:
        path: The input, for messages.
        total: Its ``total`` object.

    Raises:
        ValueError: If a sum differs from the total.
    """
    for quantity in QUANTITIES:
        sums = {kind: sum(total[kind][quantity]) for kind in KINDS}
        sums["pairs"] = sum(map(sum, total["pairs"][quantity]))
        for part, value in sums.items():
            if value != total[quantity]:
                raise ValueError(f"{path}: {part} {quantity} sum to {value}, not the total {total[quantity]}")


def merge(inputs: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    """Add the counts of several label proportions.

    Args:
        inputs: (path, parsed JSON) of each input.

    Returns:
        The merged proportions.

    Raises:
        ValueError: If the inputs have different labels or inconsistent counts.
    """
    first_path, first = inputs[0]
    labels = first["labels"]
    total = copy.deepcopy(first["total"])
    check_totals(first_path, total)
    for path, data in inputs[1:]:
        if data["labels"] != labels:
            raise ValueError(f"{path} has other labels than {first_path}")
        other = data["total"]
        check_totals(path, other)
        for quantity in QUANTITIES:
            total[quantity] += other[quantity]
            for kind in KINDS:
                total[kind][quantity] = [a + b for a, b in zip(total[kind][quantity], other[kind][quantity],
                                                               strict=True)]
            total["pairs"][quantity] = [[a + b for a, b in zip(row, other_row, strict=True)]
                                        for row, other_row in zip(total["pairs"][quantity],
                                                                  other["pairs"][quantity], strict=True)]
    check_totals(Path("merged"), total)
    return {
        "inputs": [str(path) for path, _ in inputs],
        "input_dirs": [data.get("input_dir") for _, data in inputs],
        "input_totals": [{q: data["total"][q] for q in QUANTITIES} for _, data in inputs],
        "labels": labels,
        "total": total,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Merge the inputs and write the result.

    Args:
        argv: Command-line arguments, ``sys.argv[1:]`` if None.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if len(set(args.inputs)) != len(args.inputs):
        raise ValueError("An input is given twice")
    inputs = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in args.inputs]
    merged = merge(inputs)
    for path, data in inputs:
        LOGGER.info("%s: %d documents, %d characters", path, data["total"]["documents"], data["total"]["characters"])
    LOGGER.info("Merged: %d documents, %d characters", merged["total"]["documents"], merged["total"]["characters"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".tmp")
    tmp.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
