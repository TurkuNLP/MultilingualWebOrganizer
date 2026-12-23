"""Rank Other in every document's label distributions, and extract the documents where it nearly won.

Reads a split of the topic dataset and the matching format dataset made by
``scripts/model_training/create_datasets.py`` (``save_to_disk`` Arrow shards that hold the same
documents in the same order) and writes two Parquet files to ``--output_dir``:

* ``ranks.parquet``: one row per document of the split, in dataset order, with the language and
  source (collection) and, for each label type, the three most probable labels with their
  probabilities, and the probability and rank of Other (1 = most probable). The notebook can apply
  any threshold to it.
* ``documents.parquet``: the documents where, for the topic or the format distribution, Other is
  ranked 2 to ``--max_rank`` and the top label's probability is below ``--max_top_prob``: the
  labeller (the LLM whose soft labels the datasets hold) was unsure and Other was a runner-up. They
  have the same label columns plus ``row`` (the document's row in ``ranks.parquet``), ``id``,
  ``url``, the full ``text`` and ``matched_on`` (``topic``, ``format`` or ``topic+format``).

``metadata.json`` records the settings, the label names and the counts.

Ties are ranked in label order, as the top label in ``create_datasets.py`` and
``extract_top_label_documents.py``: a label tied with Other ranks above it if it comes first.

Example:
    python scripts/data_analysis/extract_near_other_documents.py \\
        --topic_dataset results/datasets/topic/hplt-finetune \\
        --format_dataset results/datasets/format/hplt-finetune \\
        --output_dir results/statistics/near_other
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from extract_top_label_documents import LABEL_TYPES, label_names, record_batches, shard_paths

logger = logging.getLogger(__name__)

RANKED = ("top", "second", "third")
RANKS_ROW_GROUP = 1_000_000
DOCUMENTS_ROW_GROUP = 20_000
# The labels of a document are a probability distribution; a larger deviation means a broken dataset.
SUM_TOLERANCE = 1e-3


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic_dataset", type=Path, required=True, help="Topic dataset directory (has labels.json)")
    parser.add_argument("--format_dataset", type=Path, required=True, help="Format dataset with the same documents")
    parser.add_argument("--split", default="train", help="Split to read (default: train)")
    parser.add_argument("--other_label", default="Other", help="The label to rank (default: Other)")
    parser.add_argument(
        "--max_rank", type=int, default=3, help="Extract documents where Other is ranked 2 to this (default: 3)"
    )
    parser.add_argument(
        "--max_top_prob",
        type=float,
        default=0.5,
        help="... and the top label's probability is below this (default: 0.5)",
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for the Parquet files")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files")
    args = parser.parse_args()
    if args.max_rank < 2:
        parser.error("--max_rank must be at least 2")
    if not 0 < args.max_top_prob <= 1:
        parser.error("--max_top_prob must be in (0, 1]")
    return args


def label_columns(labels: pa.Array, names: list[str], other: int, label_type: str) -> dict[str, pa.Array]:
    """Rank the labels of a batch of documents.

    Args:
        labels: Fixed-size list array of label probabilities, one row per document.
        names: Label names in column order.
        other: Column index of the label to rank (Other).
        label_type: ``topic`` or ``format``, the prefix of the column names.

    Returns:
        Columns ``<type>_top``, ``<type>_second`` and ``<type>_third`` (labels, dictionary-encoded),
        their ``_prob`` columns, ``<type>_other_prob`` and ``<type>_other_rank`` (1 = most probable).

    Raises:
        ValueError: If the array does not have one row of ``len(names)`` probabilities per document,
            or a row does not sum to 1.
    """
    width = len(names)
    probs = labels.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)
    if probs.shape[0] != len(labels):
        raise ValueError(f"Expected {len(labels)} rows of {width} label probabilities, got {probs.shape}")
    sums = probs.sum(axis=1, dtype=np.float64)
    if np.any(np.abs(sums - 1) > SUM_TOLERANCE):
        worst = float(sums[np.argmax(np.abs(sums - 1))])
        raise ValueError(f"{label_type} probabilities do not sum to 1 (one row sums to {worst})")
    # A stable sort breaks ties in favour of the earlier label, like argmax in create_datasets.py.
    order = np.argsort(-probs, axis=1, kind="stable")
    rows = np.arange(len(probs))
    dictionary = pa.array(names)
    columns: dict[str, pa.Array] = {}
    for position, name in enumerate(RANKED):
        index = order[:, position]
        columns[f"{label_type}_{name}"] = pa.DictionaryArray.from_arrays(pa.array(index, pa.int8()), dictionary)
        columns[f"{label_type}_{name}_prob"] = pa.array(probs[rows, index], pa.float32())
    columns[f"{label_type}_other_prob"] = pa.array(probs[:, other], pa.float32())
    columns[f"{label_type}_other_rank"] = pa.array(np.argmax(order == other, axis=1) + 1, pa.int8())
    return columns


def near_other(columns: dict[str, pa.Array], label_type: str, max_rank: int, max_top_prob: float) -> np.ndarray:
    """Mark the documents where Other is a runner-up and the top label is uncertain.

    Args:
        columns: Output of ``label_columns`` for one label type.
        label_type: ``topic`` or ``format``.
        max_rank: Highest rank of Other that counts.
        max_top_prob: The top label's probability must be below this.

    Returns:
        A boolean mask over the documents.
    """
    rank = columns[f"{label_type}_other_rank"].to_numpy()
    top_prob = columns[f"{label_type}_top_prob"].to_numpy()
    return (rank >= 2) & (rank <= max_rank) & (top_prob < max_top_prob)


def check_outputs(output_dir: Path, overwrite: bool) -> dict[str, Path]:
    """Return the output paths, refusing to replace existing files unless asked.

    Args:
        output_dir: Output directory.
        overwrite: Whether existing files may be replaced.

    Returns:
        Paths of ``ranks``, ``documents`` and ``metadata``.

    Raises:
        FileExistsError: If an output file exists and ``overwrite`` is false.
    """
    paths = {
        "ranks": output_dir / "ranks.parquet",
        "documents": output_dir / "documents.parquet",
        "metadata": output_dir / "metadata.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{', '.join(existing)} exist; pass --overwrite to replace them")
    return paths


def extract(args: argparse.Namespace) -> None:
    """Write ``ranks.parquet``, ``documents.parquet`` and ``metadata.json``.

    Args:
        args: Parsed command-line arguments.

    Raises:
        ValueError: If the label is unknown, or if the topic and format datasets differ in shards,
            batches or document IDs.
        FileExistsError: If an output file exists and ``--overwrite`` is not given.
    """
    datasets = {"topic": args.topic_dataset, "format": args.format_dataset}
    names = {label_type: label_names(path) for label_type, path in datasets.items()}
    other = {}
    for label_type in LABEL_TYPES:
        if args.other_label not in names[label_type]:
            raise ValueError(f"{args.other_label!r} is not a {label_type} label of {datasets[label_type]}")
        other[label_type] = names[label_type].index(args.other_label)

    topic_shards = shard_paths(args.topic_dataset, args.split)
    format_shards = shard_paths(args.format_dataset, args.split)
    if [p.name for p in topic_shards] != [p.name for p in format_shards]:
        raise ValueError("The topic and format datasets have different shard files")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = check_outputs(args.output_dir, args.overwrite)
    # Written under temporary names and renamed at the end, so an interrupted run leaves no output
    # that looks complete.
    partial = {key: path.with_name(path.name + ".partial") for key, path in paths.items()}

    rows_read = 0
    documents: Counter[str] = Counter()
    selected: Counter[str] = Counter()
    ranks_pending: list[pa.Table] = []
    documents_pending: list[pa.Table] = []
    ranks_writer = documents_writer = None
    try:
        for topic_path, format_path in zip(topic_shards, format_shards):
            shard_selected = 0
            for topic_batch, format_batch in zip(record_batches(topic_path), record_batches(format_path), strict=True):
                if topic_batch.num_rows != format_batch.num_rows:
                    raise ValueError(f"Batch sizes differ in {topic_path.name}")
                if not topic_batch.column("id").equals(format_batch.column("id")):
                    raise ValueError(f"Document IDs differ between the datasets in {topic_path.name}")
                columns: dict[str, pa.Array] = {
                    "language": topic_batch.column("language"),
                    "source": topic_batch.column("source"),
                }
                masks = {}
                for label_type, batch in (("topic", topic_batch), ("format", format_batch)):
                    typed = label_columns(batch.column("labels"), names[label_type], other[label_type], label_type)
                    columns.update(typed)
                    masks[label_type] = near_other(typed, label_type, args.max_rank, args.max_top_prob)
                ranks = pa.table(columns)
                ranks_pending.append(ranks)
                if sum(t.num_rows for t in ranks_pending) >= RANKS_ROW_GROUP:
                    table = pa.concat_tables(ranks_pending)
                    if ranks_writer is None:
                        ranks_writer = pq.ParquetWriter(partial["ranks"], table.schema, compression="zstd")
                    ranks_writer.write_table(table, row_group_size=RANKS_ROW_GROUP)
                    ranks_pending = []

                mask = masks["topic"] | masks["format"]
                if mask.any():
                    matched_on = np.where(
                        masks["topic"] & masks["format"], "topic+format", np.where(masks["topic"], "topic", "format")
                    )
                    chosen = pa.array(mask)
                    picked = ranks.filter(chosen)
                    texts = topic_batch.select(["id", "url", "text"]).filter(chosen)
                    table = pa.table({
                        "row": pa.array(np.flatnonzero(mask) + rows_read, pa.int64()),
                        "id": texts.column("id"),
                        "matched_on": pa.array(matched_on[mask]),
                        **{name: picked.column(name) for name in picked.column_names},
                        "url": texts.column("url"),
                        "text": texts.column("text"),
                    })
                    documents_pending.append(table)
                    shard_selected += table.num_rows
                    for label_type in LABEL_TYPES:
                        selected[label_type] += int(masks[label_type].sum())
                    selected["either"] += int(mask.sum())
                    if sum(t.num_rows for t in documents_pending) >= DOCUMENTS_ROW_GROUP:
                        table = pa.concat_tables(documents_pending)
                        if documents_writer is None:
                            documents_writer = pq.ParquetWriter(partial["documents"], table.schema, compression="zstd")
                        documents_writer.write_table(table, row_group_size=DOCUMENTS_ROW_GROUP)
                        documents_pending = []
                for language in pc.value_counts(topic_batch.column("language")).to_pylist():
                    documents[language["values"]] += language["counts"]
                rows_read += topic_batch.num_rows
            logger.info("%s: %d documents selected (%s read so far)", topic_path.name, shard_selected, f"{rows_read:,}")

        for key, pending in (("ranks", ranks_pending), ("documents", documents_pending)):
            if not pending:
                continue
            table = pa.concat_tables(pending)
            if key == "ranks":
                if ranks_writer is None:
                    ranks_writer = pq.ParquetWriter(partial["ranks"], table.schema, compression="zstd")
                ranks_writer.write_table(table, row_group_size=RANKS_ROW_GROUP)
            else:
                if documents_writer is None:
                    documents_writer = pq.ParquetWriter(partial["documents"], table.schema, compression="zstd")
                documents_writer.write_table(table, row_group_size=DOCUMENTS_ROW_GROUP)
    finally:
        for writer in (ranks_writer, documents_writer):
            if writer is not None:
                writer.close()

    if rows_read == 0:
        raise ValueError(f"The {args.split} split has no documents")
    if documents_writer is None:
        raise ValueError("No document matched; check --max_rank and --max_top_prob")
    written = {key: pq.ParquetFile(partial[key]).metadata.num_rows for key in ("ranks", "documents")}
    if written["ranks"] != rows_read or written["documents"] != selected["either"]:
        raise ValueError(f"Wrote {written} rows, expected {rows_read} and {selected['either']}")

    metadata = {
        "topic_dataset": str(args.topic_dataset),
        "format_dataset": str(args.format_dataset),
        "split": args.split,
        "other_label": args.other_label,
        "max_rank": args.max_rank,
        "max_top_prob": args.max_top_prob,
        "label_names": names,
        "documents": rows_read,
        "documents_per_language": dict(sorted(documents.items())),
        "selected": {
            "topic": selected["topic"],
            "format": selected["format"],
            "topic or format": selected["either"],
        },
    }
    with partial["metadata"].open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    for key, path in paths.items():
        partial[key].replace(path)
    logger.info(
        "%s documents ranked; %s selected (topic %s, format %s) in %s",
        f"{rows_read:,}",
        f"{selected['either']:,}",
        f"{selected['topic']:,}",
        f"{selected['format']:,}",
        args.output_dir,
    )


def main() -> None:
    """Run the extraction from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    extract(parse_args())


if __name__ == "__main__":
    main()
