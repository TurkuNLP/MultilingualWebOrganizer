"""Export the HPLT-WebOrganizer training data as the Hugging Face dataset release.

Reads the topic and format datasets made by ``create_datasets.py`` (``results/datasets/{topic,format}/hplt-finetune``,
which hold the same pages in the same order) and the near-duplicate reports of ``find_duplicates.py``
(``results/statistics/duplicates/{topic,format}/hplt-finetune``), and writes the layout that the dataset card
(``docs/HuggingFace/hplt_weborganizer_data_hf_readme.md``) describes:

    <output dir>/data/<language code>/<split>.parquet
    <output dir>/removed_duplicates.tsv
    <output dir>/README.md                     (only with --readme)

Each row is one page: ``id``, ``url``, ``text``, ``language`` (HPLT 4.0 code, e.g. ``fin_Latn``), ``collection``
(``clean``, ``noisy`` or ``poor``), ``topic``, ``topic_probs``, ``format``, ``format_probs`` and
``near_duplicate_cluster``.

What the export changes:

* **Duplicates of training pages are left out of validation and test.** A validation or test page whose
  near-duplicate cluster contains a training page (``leak`` = 1 in ``duplicates.tsv``; the clusters include exact
  duplicates) is not written; it is listed in ``removed_duplicates.tsv`` instead. With the duplicate report of
  2026-11-12 these are 340 validation and 1,696 test pages, so the released test split is the test set of the model
  card. Training pages are all kept: ``near_duplicate_cluster`` marks the ones in a cluster.
* **Label names are display names** (``scripts/data_analysis/label_display.py``): the stored "Bad example" is
  released as "Incoherent". The probability lists keep the stored label order, so only names change.
* ``topic`` and ``format`` are the most probable labels (the first in label order on a tie, as ``numpy.argmax``).

The export stops with an error if the two datasets differ in any page's ID, language, collection or URL, a
distribution does not have one probability per label, holds a negative or non-finite value, or does not sum to 1
within 0.001, a duplicate-report row does not match the page at its row, a language has no code in
``data/qwen_label_languages.txt``, a page ID occurs twice, or a language is missing from a split. Output is
written to ``<output dir>.partial`` and renamed when every check has passed; neither may exist beforehand.

Besides the release folder, ``--summary`` gets a JSON file with the counts per split, collection and language,
the removed pages, and each label's top-label count and probability sum, for checking the dataset card's tables.

Only numpy and pyarrow are needed (the python-data module on Roihu's CPU nodes); the datasets are read with
pyarrow from the Arrow files listed in each split's ``state.json``.

Example (from the repository root, or with hpc/roihu/export_dataset_release.sh):
    python scripts/data_processing/export_dataset_release.py \\
        --output_dir results/datasets/release/HPLT-WebOrganizer-data \\
        --summary results/statistics/dataset_release/summary.json \\
        --readme docs/HuggingFace/hplt_weborganizer_data_hf_readme.md
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "data_analysis"))

from label_display import display_label  # noqa: E402  (needs the path above)

LOGGER = logging.getLogger("export_dataset_release")

SPLITS = ("train", "validation", "test")   # dataset order, as in find_duplicates.py (training split first)
TRAIN_SPLIT = "train"
COLLECTIONS = {"clean_random": "clean", "noisy_random": "noisy", "poor_random": "poor"}
LABEL_TYPES = ("topic", "format")
MATCHED_COLUMNS = ("id", "language", "source", "url")   # must be identical in the topic and format datasets
PROBABILITY_TOLERANCE = 1e-3
CHUNK_ROWS = 10_000          # rows read and checked at a time
ROW_GROUP_ROWS = 10_000      # rows per Parquet row group (about 35 MB of text)
OUTPUT_COLUMNS = ("id", "url", "text", "language", "collection", "topic", "topic_probs", "format", "format_probs",
                  "near_duplicate_cluster")
REMOVED_COLUMNS = ("id", "split", "language", "collection", "cluster", "estimated_jaccard_to_first")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic_dataset", type=Path, default=REPO / "results/datasets/topic/hplt-finetune",
                        help="Topic dataset saved by create_datasets.py (default: %(default)s)")
    parser.add_argument("--format_dataset", type=Path, default=REPO / "results/datasets/format/hplt-finetune",
                        help="Format dataset with the same pages (default: %(default)s)")
    parser.add_argument("--topic_duplicates", type=Path, default=REPO / "results/statistics/duplicates/topic/hplt-finetune",
                        help="find_duplicates.py output for the topic dataset (default: %(default)s)")
    parser.add_argument("--format_duplicates", type=Path,
                        default=REPO / "results/statistics/duplicates/format/hplt-finetune",
                        help="find_duplicates.py output for the format dataset, checked against the topic one "
                             "(default: %(default)s)")
    parser.add_argument("--languages_file", type=Path, default=REPO / "data/qwen_label_languages.txt",
                        help="'<Language name>: <HPLT code>' per line (default: %(default)s)")
    parser.add_argument("--output_dir", type=Path, required=True, help="Release folder to create")
    parser.add_argument("--summary", type=Path, required=True, help="JSON file for the export summary")
    parser.add_argument("--readme", type=Path, help="Dataset card to copy into the release folder as README.md")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS,
                        help="Splits to export, e.g. only validation for a quick test (default: all)")
    parser.add_argument("--no_text", action="store_true",
                        help="Leave out the text column (IDs, URLs and labels only)")
    parser.add_argument("--compression", default="zstd", help="Parquet compression codec (default: %(default)s)")
    return parser.parse_args()


def language_codes(path: Path) -> dict[str, str]:
    """Map the datasets' language names (e.g. ``norwegian_bokmål``) to HPLT 4.0 codes (``nob_Latn``).

    Raises:
        ValueError: If a line is not ``<Language name>: <code>`` or a name or code repeats.
    """
    codes: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        name, separator, code = line.partition(": ")
        if not separator or not name.strip() or not code.strip():
            raise ValueError(f"{path}:{line_number}: expected '<Language name>: <code>', got {line!r}")
        key = name.strip().lower().replace(" ", "_")
        if key in codes or code.strip() in codes.values():
            raise ValueError(f"{path}:{line_number}: language {name!r} or code {code!r} repeats")
        codes[key] = code.strip()
    return codes


def split_files(dataset: Path, split: str) -> list[Path]:
    """The Arrow data files of a saved split, in order.

    Raises:
        ValueError: If the split has an indices mapping (it should be saved flattened) or lists no files.
    """
    state = json.loads((dataset / split / "state.json").read_text(encoding="utf-8"))
    if state.get("_indices_data_files"):
        raise ValueError(f"{dataset / split} has an indices mapping; save it with flatten_indices() first")
    files = [dataset / split / item["filename"] for item in state["_data_files"]]
    if not files:
        raise ValueError(f"{dataset / split} lists no data files")
    return files


def open_stream(path: Path) -> pa.RecordBatchStreamReader:
    """Open an Arrow stream file memory-mapped.

    The memory map is not closed explicitly: batches read from it reference its memory, and the map stays alive
    as long as they do.
    """
    return pa.ipc.open_stream(pa.memory_map(str(path)))


def count_rows(files: Sequence[Path]) -> int:
    """Number of rows in a split's Arrow files (reads batch headers only)."""
    return sum(batch.num_rows for path in files for batch in open_stream(path))


def chunks(files: Sequence[Path], columns: Sequence[str], size: int) -> Iterator[pa.Table]:
    """The split's rows in tables of exactly ``size`` rows (the last one may be shorter), with ``columns`` only.

    Raises:
        ValueError: If a file lacks one of the columns.
    """
    pending: pa.Table | None = None
    for path in files:
        reader = open_stream(path)
        missing = [c for c in columns if c not in reader.schema.names]
        if missing:
            raise ValueError(f"{path} has no column(s) {missing}")
        for batch in reader:
            table = pa.Table.from_batches([batch]).select(list(columns))
            pending = table if pending is None else pa.concat_tables([pending, table])
            while pending.num_rows >= size:
                yield pending.slice(0, size)
                pending = pending.slice(size)
    if pending is not None and pending.num_rows:
        yield pending


def distributions(column: pa.ChunkedArray, n_labels: int, where: str) -> np.ndarray:
    """A chunk's label distributions as a (rows, labels) float32 matrix, checked.

    Raises:
        ValueError: If a distribution is null, has the wrong length, holds a negative, non-finite or null value, or
            does not sum to 1 within ``PROBABILITY_TOLERANCE``.
    """
    array = column.combine_chunks()
    if array.null_count:
        raise ValueError(f"{where}: {array.null_count} page(s) without a label distribution")
    if pa.types.is_fixed_size_list(array.type):
        if array.type.list_size != n_labels:
            raise ValueError(f"{where}: {array.type.list_size} probabilities per page for {n_labels} labels")
    elif pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        lengths = pc.list_value_length(array).to_numpy(zero_copy_only=False)
        if (lengths != n_labels).any():
            raise ValueError(f"{where}: a page has {int(lengths[lengths != n_labels][0])} probabilities "
                             f"for {n_labels} labels")
    else:
        raise ValueError(f"{where}: label distributions have type {array.type}, expected a list of floats")
    values = array.flatten()
    if values.null_count:
        raise ValueError(f"{where}: a label distribution holds a null probability")
    matrix = values.to_numpy(zero_copy_only=False).reshape(-1, n_labels)
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{where}: a label distribution holds a negative or non-finite probability")
    sums = matrix.sum(axis=1, dtype=np.float64)
    bad = np.flatnonzero(np.abs(sums - 1) > PROBABILITY_TOLERANCE)
    if len(bad):
        raise ValueError(f"{where}: {len(bad)} distribution(s) do not sum to 1 (e.g. row {int(bad[0])}: "
                         f"{sums[bad[0]]:.6f})")
    return matrix


@dataclass
class DuplicateReport:
    """The rows of ``duplicates.tsv``, sorted by global dataset row (splits in ``SPLITS`` order)."""

    rows: np.ndarray        # int64, global row index
    clusters: np.ndarray    # int64, the cluster's first (smallest) row
    leaks: np.ndarray       # bool: a validation or test page whose cluster contains a training page
    ids: list[str]
    splits: list[str]
    similarity: list[str]   # estimated Jaccard similarity to the cluster's first page, as written

    @classmethod
    def read(cls, directory: Path) -> DuplicateReport:
        """Read ``duplicates.tsv`` from a find_duplicates.py output folder.

        Raises:
            ValueError: If the file lacks a column, a row repeats, or a training row is marked as a leak.
        """
        path = directory / "duplicates.tsv"
        with path.open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle, delimiter="\t"))
        needed = {"cluster", "split", "row", "id", "estimated_jaccard_to_first", "leak"}
        if not records or needed - set(records[0]):
            raise ValueError(f"{path}: expected the columns {sorted(needed)}")
        records.sort(key=lambda record: int(record["row"]))
        report = cls(
            rows=np.array([int(r["row"]) for r in records], dtype=np.int64),
            clusters=np.array([int(r["cluster"]) for r in records], dtype=np.int64),
            leaks=np.array([r["leak"] == "1" for r in records], dtype=bool),
            ids=[r["id"] for r in records],
            splits=[r["split"] for r in records],
            similarity=[r["estimated_jaccard_to_first"] for r in records],
        )
        if len(np.unique(report.rows)) != len(report.rows):
            raise ValueError(f"{path}: a row occurs twice")
        if any(leak and split == TRAIN_SPLIT for leak, split in zip(report.leaks, report.splits)):
            raise ValueError(f"{path}: a {TRAIN_SPLIT} page is marked as a leak")
        return report

    def key(self) -> list[tuple]:
        """Every row's (row, cluster, split, id, leak), for comparing two reports."""
        return list(zip(self.rows.tolist(), self.clusters.tolist(), self.splits, self.ids, self.leaks.tolist()))


class LanguageWriters:
    """One Parquet file per language for one split, written in row groups.

    Rows arrive in blocks of one language (the datasets are ordered by collection, then language), so only the
    current language's rows are buffered; a file stays open until the split is finished.
    """

    def __init__(self, root: Path, split: str, schema: pa.Schema, compression: str) -> None:
        self.root, self.split, self.schema, self.compression = root, split, schema, compression
        self.writers: dict[str, pq.ParquetWriter] = {}
        self.rows: Counter[str] = Counter()
        self.current: str | None = None
        self.buffer: list[pa.Table] = []
        self.buffered = 0

    def add(self, code: str, table: pa.Table) -> None:
        """Queue one language's rows; write a row group when the language changes or the buffer is full."""
        if code != self.current:
            self.flush()
            self.current = code
        self.buffer.append(table)
        self.buffered += table.num_rows
        if self.buffered >= ROW_GROUP_ROWS:
            self.flush()

    def flush(self) -> None:
        """Write the buffered rows of the current language as one row group."""
        if not self.buffer:
            return
        code = self.current
        table = pa.concat_tables(self.buffer).cast(self.schema)
        if code not in self.writers:
            path = self.root / "data" / code / f"{self.split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writers[code] = pq.ParquetWriter(
                path, self.schema, compression=self.compression,
                use_dictionary=["language", "collection", "topic", "format"])
        self.writers[code].write_table(table, row_group_size=max(table.num_rows, 1))
        self.rows[code] += table.num_rows
        self.buffer, self.buffered = [], 0

    def close(self) -> Counter[str]:
        """Write what is left, close every file and return the rows written per language."""
        self.flush()
        for writer in self.writers.values():
            writer.close()
        return self.rows


def output_schema(probability_type: pa.DataType, with_text: bool) -> pa.Schema:
    """The release schema, in the dataset card's column order."""
    fields = {
        "id": pa.string(), "url": pa.string(), "text": pa.string(), "language": pa.string(),
        "collection": pa.string(), "topic": pa.string(), "topic_probs": probability_type, "format": pa.string(),
        "format_probs": probability_type, "near_duplicate_cluster": pa.int64(),
    }
    return pa.schema([(name, fields[name]) for name in OUTPUT_COLUMNS if with_text or name != "text"])


def runs(values: list[str]) -> Iterator[tuple[str, int, int]]:
    """Runs of equal adjacent values as (value, start, stop)."""
    start = 0
    for value, group in itertools.groupby(values):
        length = sum(1 for _ in group)
        yield value, start, start + length
        start += length


def export(args: argparse.Namespace, partial: Path) -> dict:
    """Write the release into ``partial`` and return the summary.

    Raises:
        ValueError: On any mismatch or malformed input (see the module docstring).
    """
    codes = language_codes(args.languages_file)
    labels = {}
    for label_type, dataset in (("topic", args.topic_dataset), ("format", args.format_dataset)):
        stored = json.loads((dataset / "labels.json").read_text(encoding="utf-8"))
        if stored.get("label_type") != label_type:
            raise ValueError(f"{dataset}/labels.json is for {stored.get('label_type')!r}, not {label_type!r}")
        labels[label_type] = [display_label(name) for name in stored["label_names"]]
        if len(set(labels[label_type])) != len(labels[label_type]):
            raise ValueError(f"{label_type}: two labels have the same display name")
    LOGGER.info("Labels (display names): %s", labels)

    report = DuplicateReport.read(args.topic_duplicates)
    if report.key() != DuplicateReport.read(args.format_duplicates).key():
        raise ValueError(f"{args.topic_duplicates} and {args.format_duplicates} report different clusters or leaks")
    duplicate_summary = json.loads((args.topic_duplicates / "summary.json").read_text(encoding="utf-8"))

    # Global row offsets: the duplicate report numbers rows over all splits in SPLITS order.
    files = {name: {split: split_files(dataset, split) for split in SPLITS}
             for name, dataset in (("topic", args.topic_dataset), ("format", args.format_dataset))}
    sizes = {split: count_rows(files["topic"][split]) for split in SPLITS}
    if sizes != duplicate_summary["documents"]:
        raise ValueError(f"split sizes {sizes} differ from those of the duplicate report "
                         f"{duplicate_summary['documents']}")
    offsets = dict(zip(SPLITS, np.cumsum([0] + [sizes[s] for s in SPLITS[:-1]]).tolist()))
    for row, split in zip(report.rows.tolist(), report.splits):
        if not offsets[split] <= row < offsets[split] + sizes[split]:
            raise ValueError(f"duplicate report row {row} ({split}) lies outside that split's rows")
    LOGGER.info("Split sizes %s; %d pages in near-duplicate clusters", sizes, len(report.rows))

    readers = {"topic": ["id", "language", "source", "url", "labels"] + ([] if args.no_text else ["text"]),
               "format": ["id", "language", "source", "url", "labels"]}
    schema = None
    summary_splits = {}
    all_ids: list[pa.ChunkedArray] = []
    removed_rows: list[list[str]] = []
    for split in args.splits:
        started = time.monotonic()
        offset = offsets[split]
        writers: LanguageWriters | None = None
        pages: Counter[tuple[str, str]] = Counter()          # (language code, collection)
        removed: Counter[tuple[str, str]] = Counter()
        matched_report_rows = 0
        top_counts = {t: np.zeros(len(labels[t]), dtype=np.int64) for t in LABEL_TYPES}
        probability_sums = {t: np.zeros(len(labels[t]), dtype=np.float64) for t in LABEL_TYPES}
        position = 0
        pairs = itertools.zip_longest(chunks(files["topic"][split], readers["topic"], CHUNK_ROWS),
                                      chunks(files["format"][split], readers["format"], CHUNK_ROWS))
        for topic_chunk, format_chunk in pairs:
            where = f"{split} rows {position}-{position + CHUNK_ROWS - 1}"
            if topic_chunk is None or format_chunk is None or topic_chunk.num_rows != format_chunk.num_rows:
                raise ValueError(f"{where}: the topic and format datasets have different numbers of rows")
            n = topic_chunk.num_rows
            for column in MATCHED_COLUMNS:
                if topic_chunk[column].null_count:
                    raise ValueError(f"{where}: {topic_chunk[column].null_count} null value(s) in {column!r}")
                if not topic_chunk[column].equals(format_chunk[column]):
                    raise ValueError(f"{where}: the topic and format datasets differ in {column!r}")
            if not args.no_text and topic_chunk["text"].null_count:
                raise ValueError(f"{where}: a page has no text")
            matrices = {"topic": distributions(topic_chunk["labels"], len(labels["topic"]), f"{where}, topic"),
                        "format": distributions(format_chunk["labels"], len(labels["format"]), f"{where}, format")}

            # Near-duplicate clusters, matched by global row and checked by ID.
            global_rows = np.arange(offset + position, offset + position + n, dtype=np.int64)
            index = np.searchsorted(report.rows, global_rows)
            clipped = np.minimum(index, len(report.rows) - 1)
            in_cluster = (index < len(report.rows)) & (report.rows[clipped] == global_rows)
            ids = topic_chunk["id"].to_pylist()
            for offset_in_chunk in np.flatnonzero(in_cluster):
                entry = int(clipped[offset_in_chunk])
                if report.ids[entry] != ids[offset_in_chunk] or report.splits[entry] != split:
                    raise ValueError(f"{where}: duplicate report row {int(report.rows[entry])} is "
                                     f"{report.ids[entry]!r} ({report.splits[entry]}), the dataset has "
                                     f"{ids[offset_in_chunk]!r} ({split})")
            matched_report_rows += int(in_cluster.sum())
            leak = in_cluster & report.leaks[clipped]
            cluster = pa.array(np.where(in_cluster, report.clusters[clipped], 0), type=pa.int64(),
                               mask=~in_cluster)

            language_names = topic_chunk["language"].to_pylist()
            unknown = sorted(set(language_names) - set(codes))
            if unknown:
                raise ValueError(f"{where}: no language code for {unknown} in {args.languages_file}")
            language = [codes[name] for name in language_names]
            sources = topic_chunk["source"].to_pylist()
            unknown = sorted(set(sources) - set(COLLECTIONS))
            if unknown:
                raise ValueError(f"{where}: unknown source(s) {unknown}; expected {sorted(COLLECTIONS)}")
            collection = [COLLECTIONS[source] for source in sources]

            columns = {
                "id": topic_chunk["id"], "url": topic_chunk["url"], "language": pa.array(language),
                "collection": pa.array(collection), "near_duplicate_cluster": cluster,
            }
            if not args.no_text:
                columns["text"] = topic_chunk["text"]
            for label_type, chunk in (("topic", topic_chunk), ("format", format_chunk)):
                top = matrices[label_type].argmax(axis=1)
                columns[label_type] = pa.array(labels[label_type]).take(pa.array(top))
                columns[f"{label_type}_probs"] = chunk["labels"]
            if schema is None:
                schema = output_schema(topic_chunk["labels"].type, not args.no_text)
                if format_chunk["labels"].type != topic_chunk["labels"].type:
                    raise ValueError("the topic and format distributions have different Arrow types")
            table = pa.table({name: columns[name] for name in schema.names}).cast(schema)

            # Leave out validation and test pages that duplicate a training page, and list them.
            for offset_in_chunk in np.flatnonzero(leak):
                entry = int(clipped[offset_in_chunk])
                removed_rows.append([ids[offset_in_chunk], split, language[offset_in_chunk],
                                     collection[offset_in_chunk], str(int(report.clusters[entry])),
                                     report.similarity[entry]])
                removed[language[offset_in_chunk], collection[offset_in_chunk]] += 1
            keep = ~leak
            table = table.filter(pa.array(keep))
            kept_language = [code for code, k in zip(language, keep) if k]
            for label_type in LABEL_TYPES:
                kept_matrix = matrices[label_type][keep]
                top_counts[label_type] += np.bincount(kept_matrix.argmax(axis=1), minlength=len(labels[label_type]))
                probability_sums[label_type] += kept_matrix.sum(axis=0, dtype=np.float64)
            for code, kept_collection in zip(kept_language, (c for c, k in zip(collection, keep) if k)):
                pages[code, kept_collection] += 1
            all_ids.append(table["id"])

            if writers is None:
                writers = LanguageWriters(partial, split, schema, args.compression)
            for code, start, stop in runs(kept_language):
                writers.add(code, table.slice(start, stop - start))
            position += n
            if position % 500_000 < CHUNK_ROWS:
                LOGGER.info("%s: %d / %d rows (%.0f s)", split, position, sizes[split], time.monotonic() - started)

        if position != sizes[split]:
            raise ValueError(f"{split}: read {position} rows, expected {sizes[split]}")
        expected_report_rows = sum(1 for s in report.splits if s == split)
        if matched_report_rows != expected_report_rows:
            raise ValueError(f"{split}: matched {matched_report_rows} of the duplicate report's "
                             f"{expected_report_rows} rows")
        expected_removed = int(sum(1 for s, leak in zip(report.splits, report.leaks) if s == split and leak))
        if sum(removed.values()) != expected_removed:
            raise ValueError(f"{split}: removed {sum(removed.values())} pages, the report has {expected_removed} leaks")
        written = writers.close() if writers is not None else Counter()
        missing = sorted(set(codes.values()) - set(written))
        if missing:
            raise ValueError(f"{split}: no pages for {missing}")
        per_language = Counter()
        for (code, _), count in pages.items():
            per_language[code] += count
        if dict(written) != dict(per_language):
            raise ValueError(f"{split}: rows written per language differ from the rows counted")
        kept_total = sum(written.values())
        summary_splits[split] = {
            "pages": kept_total,
            "removed_duplicates": sum(removed.values()),
            "read": sizes[split],
            "by_collection": {c: sum(v for (_, cc), v in pages.items() if cc == c) for c in COLLECTIONS.values()},
            "removed_by_collection": {c: sum(v for (_, cc), v in removed.items() if cc == c)
                                      for c in COLLECTIONS.values()},
            "by_language": {code: {"pages": written[code],
                                   **{c: pages[code, c] for c in COLLECTIONS.values()},
                                   "removed_duplicates": sum(v for (cc, _), v in removed.items() if cc == code)}
                            for code in sorted(written)},
            "labels": {t: {name: {"top_label_pages": int(top_counts[t][i]),
                                  "probability_sum": float(probability_sums[t][i])}
                           for i, name in enumerate(labels[t])} for t in LABEL_TYPES},
        }
        LOGGER.info("%s: wrote %d pages in %d files, removed %d duplicates of training pages (%.0f s)", split,
                    kept_total, len(written), sum(removed.values()), time.monotonic() - started)

    ids = pa.chunked_array(all_ids, type=pa.string())
    if len(pc.unique(ids)) != len(ids):
        raise ValueError("a page ID occurs more than once in the release")

    with (partial / "removed_duplicates.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(REMOVED_COLUMNS)
        writer.writerows(removed_rows)
    return {
        "inputs": {
            "topic_dataset": str(args.topic_dataset), "format_dataset": str(args.format_dataset),
            "topic_duplicates": str(args.topic_duplicates), "format_duplicates": str(args.format_duplicates),
            "languages_file": str(args.languages_file),
        },
        "settings": {"splits": args.splits, "text": not args.no_text, "compression": args.compression,
                     "row_group_rows": ROW_GROUP_ROWS, "probability_tolerance": PROBABILITY_TOLERANCE},
        "labels": labels,
        "schema": [f"{field.name}: {field.type}" for field in schema],
        "splits": summary_splits,
    }


def check_files(partial: Path, summary: dict) -> None:
    """Re-open every written Parquet file and check its row count and schema against the summary.

    Raises:
        ValueError: If a file's row count or schema differs, or an unexpected file exists.
    """
    expected = {(code, split): entry["pages"]
                for split, details in summary["splits"].items() for code, entry in details["by_language"].items()}
    found = {(path.parent.name, path.stem): path for path in (partial / "data").glob("*/*.parquet")}
    if set(found) != set(expected):
        raise ValueError(f"files differ from the summary: {sorted(set(found) ^ set(expected))[:5]}")
    schema = None
    for key, path in found.items():
        metadata = pq.read_metadata(path)
        if metadata.num_rows != expected[key]:
            raise ValueError(f"{path}: {metadata.num_rows} rows, expected {expected[key]}")
        file_schema = pq.read_schema(path).remove_metadata()
        if schema is None:
            schema = file_schema
        elif not file_schema.equals(schema):
            raise ValueError(f"{path}: schema differs from the other files")


def main() -> None:
    """Export the release, check it and move it into place."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if [s for s in SPLITS if s in args.splits] != list(args.splits) or len(set(args.splits)) != len(args.splits):
        raise ValueError(f"--splits must list distinct splits in the order {list(SPLITS)}")
    partial = args.output_dir.with_name(args.output_dir.name + ".partial")
    for path in (args.output_dir, partial):
        if path.exists():
            raise FileExistsError(f"{path} exists; remove it or choose another --output_dir")
    if args.readme is not None and not args.readme.is_file():
        raise FileNotFoundError(args.readme)
    partial.mkdir(parents=True)

    started = time.monotonic()
    summary = export(args, partial)
    check_files(partial, summary)
    if args.readme is not None:
        shutil.copyfile(args.readme, partial / "README.md")
        summary["inputs"]["readme"] = str(args.readme)
    summary["written"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["output_dir"] = str(args.output_dir)
    partial.rename(args.output_dir)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s and %s in %.0f s; pages per split: %s", args.output_dir, args.summary,
                time.monotonic() - started, {s: d["pages"] for s, d in summary["splits"].items()})


if __name__ == "__main__":
    main()
