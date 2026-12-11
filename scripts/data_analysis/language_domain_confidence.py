"""Summarise website domains and labeller confidence per language for one HPLT collection.

Reads the topic dataset and the matching format dataset made by
``scripts/model_training/create_datasets.py`` (``save_to_disk`` Arrow shards that hold the same
documents in the same order, checked on the ``id`` column), keeps the documents of one
``source`` (default ``clean_random``) from the chosen splits, and writes two tables for
``notebooks/clean_language_label_differences.ipynb``:

- ``domain_label_sums.parquet``: per language and website domain, the number of documents and
  the summed Qwen label probabilities of both label types (columns ``topic:<label>`` and
  ``format:<label>``). From these the notebook can recompute a language's label distribution
  with large domains down-weighted or left out. Domains with a single document in a language
  are pooled into one row, ``(single-document domains)``, whose ``domains`` column counts them;
  every other row is one domain (``domains`` = 1). Documents without a URL are one row,
  ``(no URL)``.
- ``documents.parquet``: one row per document with the language, for each label type the top
  label, its probability and the entropy of the label distribution in bits, the text length in
  characters, and how many documents of the language share the document's domain.

A domain is the URL's host name, lower-cased and without a leading ``www.``, as in the
notebooks (so ``xh.airbnb.com`` and ``airbnb.com`` are different domains).

``summary.json`` has the settings, the label names and per-language counts.

Reads Arrow shards with pyarrow only (no ``datasets`` or pandas), so it runs with Roihu's
python-data module on a CPU node.

Example:
    python scripts/data_analysis/language_domain_confidence.py \\
        --topic_dataset results/datasets/topic/hplt-finetune \\
        --format_dataset results/datasets/format/hplt-finetune \\
        --output_dir results/statistics/language_domain_confidence/clean_random
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# The Arrow shard readers of the top-label extraction script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_top_label_documents import label_names, record_batches, shard_paths  # noqa: E402

LOGGER = logging.getLogger(__name__)

LABEL_TYPES = ("topic", "format")
NO_URL = "(no URL)"
SINGLE_DOCUMENT_DOMAINS = "(single-document domains)"
# Label distributions are stored as float32; their sums may be off by rounding only.
PROBABILITY_TOLERANCE = 1e-3


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Arguments to parse instead of ``sys.argv``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic_dataset", type=Path, required=True, help="Topic dataset directory (has labels.json)")
    parser.add_argument("--format_dataset", type=Path, required=True, help="Format dataset with the same documents")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                        help="Splits to read (default: train validation test)")
    parser.add_argument("--source", default="clean_random", help="Value of the source column to keep")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_batches", type=int, default=None,
                        help="Read only this many record batches per split (for testing)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    return parser.parse_args(argv)


def domain_of(url: str | None) -> str:
    """Return the website domain of a URL as the notebooks define it.

    Args:
        url: The document URL, or None.

    Returns:
        The lower-cased host name without a leading ``www.``, or ``(no URL)``.

    Raises:
        ValueError: If a URL has no host name.
    """
    if not url:
        return NO_URL
    host = urlsplit(url).hostname
    if not host:
        raise ValueError(f"URL without a host name: {url!r}")
    return host.removeprefix("www.")


def probabilities(column: pa.Array, width: int, where: str) -> np.ndarray:
    """Convert a fixed-size list column of label distributions to a checked 2-D array.

    Args:
        column: The ``labels`` column of a record batch.
        width: Number of labels.
        where: Description of the batch for error messages.

    Returns:
        A (documents, labels) float64 array.

    Raises:
        ValueError: If a distribution is missing, has the wrong width, or doesn't sum to 1.
    """
    if column.null_count:
        raise ValueError(f"{where}: {column.null_count} documents have no label distribution")
    values = column.flatten().to_numpy(zero_copy_only=False).astype(np.float64)
    if values.size != len(column) * width:
        raise ValueError(f"{where}: label distributions don't have {width} values")
    probs = values.reshape(len(column), width)
    sums = probs.sum(axis=1)
    if (probs < 0).any() or (np.abs(sums - 1) > PROBABILITY_TOLERANCE).any():
        raise ValueError(f"{where}: a label distribution is negative or doesn't sum to 1 (worst sum {sums[np.argmax(np.abs(sums - 1))]})")
    return probs / sums[:, None]


def entropy_bits(probs: np.ndarray) -> np.ndarray:
    """Return the entropy of each row's distribution in bits.

    Args:
        probs: A (documents, labels) array of distributions.

    Returns:
        One entropy per row, between 0 and log2(labels).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probs > 0, -probs * np.log2(probs), 0.0)
    return terms.sum(axis=1)


class DomainSums:
    """Summed label probabilities per (language, domain), in growable arrays."""

    def __init__(self, width: int) -> None:
        """Start empty.

        Args:
            width: Number of summed values per row (topic and format labels together).
        """
        self.index: dict[tuple[str, str], int] = {}
        self.counts = np.zeros(1024, dtype=np.int64)
        self.sums = np.zeros((1024, width), dtype=np.float64)

    def add(self, keys: list[tuple[str, str]], values: np.ndarray) -> None:
        """Add one batch of documents.

        Args:
            keys: (language, domain) of each document.
            values: The documents' label probabilities, one row per key.
        """
        rows = np.empty(len(keys), dtype=np.int64)
        for i, key in enumerate(keys):
            row = self.index.get(key)
            if row is None:
                row = self.index[key] = len(self.index)
            rows[i] = row
        if len(self.index) > len(self.counts):
            size = max(len(self.index), 2 * len(self.counts))
            self.counts = np.concatenate([self.counts, np.zeros(size - len(self.counts), dtype=np.int64)])
            self.sums = np.vstack([self.sums, np.zeros((size - len(self.sums), self.sums.shape[1]))])
        np.add.at(self.counts, rows, 1)
        np.add.at(self.sums, rows, values)


def summarise(args: argparse.Namespace) -> None:
    """Read the documents and write the two tables and the summary.

    Args:
        args: Parsed command-line arguments.

    Raises:
        FileExistsError: If outputs exist and ``--overwrite`` is not given.
        ValueError: If the datasets differ in shards, batches or document IDs, a label
            distribution is malformed, or no document has the chosen source.
    """
    outputs = [args.output_dir / name for name in ("domain_label_sums.parquet", "documents.parquet", "summary.json")]
    for path in outputs:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    names = {"topic": label_names(args.topic_dataset), "format": label_names(args.format_dataset)}
    sums = DomainSums(sum(len(labels) for labels in names.values()))
    document_columns: dict[str, list[np.ndarray]] = {name: [] for name in (
        "topic_top", "topic_top_probability", "topic_entropy_bits",
        "format_top", "format_top_probability", "format_entropy_bits", "characters")}
    languages: list[str] = []
    domains: list[str] = []
    per_split: Counter[str] = Counter()

    for split in args.splits:
        topic_shards = shard_paths(args.topic_dataset, split)
        format_shards = shard_paths(args.format_dataset, split)
        if [p.name for p in topic_shards] != [p.name for p in format_shards]:
            raise ValueError(f"{split}: the topic and format datasets have different shard files")
        batches_read = 0
        for topic_path, format_path in zip(topic_shards, format_shards):
            if args.max_batches is not None and batches_read >= args.max_batches:
                break
            for topic_batch, format_batch in zip(record_batches(topic_path), record_batches(format_path), strict=True):
                if args.max_batches is not None and batches_read >= args.max_batches:
                    break
                batches_read += 1
                where = f"{split}/{topic_path.name}"
                if topic_batch.num_rows != format_batch.num_rows:
                    raise ValueError(f"{where}: batch sizes differ between the datasets")
                mask = pc.equal(topic_batch.column("source"), args.source)
                if not pc.any(mask).as_py():
                    continue
                topic_rows = topic_batch.filter(mask)
                format_rows = format_batch.filter(mask)
                if topic_rows.column("id") != format_rows.column("id"):
                    raise ValueError(f"{where}: document IDs differ between the datasets")
                probs = {"topic": probabilities(topic_rows.column("labels"), len(names["topic"]), where),
                         "format": probabilities(format_rows.column("labels"), len(names["format"]), where)}
                batch_languages = topic_rows.column("language").to_pylist()
                batch_domains = [domain_of(url) for url in topic_rows.column("url").to_pylist()]
                sums.add(list(zip(batch_languages, batch_domains)), np.hstack([probs["topic"], probs["format"]]))
                for label_type in LABEL_TYPES:
                    document_columns[f"{label_type}_top"].append(probs[label_type].argmax(axis=1).astype(np.int8))
                    document_columns[f"{label_type}_top_probability"].append(probs[label_type].max(axis=1).astype(np.float32))
                    document_columns[f"{label_type}_entropy_bits"].append(entropy_bits(probs[label_type]).astype(np.float32))
                document_columns["characters"].append(
                    pc.utf8_length(topic_rows.column("text")).to_numpy(zero_copy_only=False).astype(np.int32))
                languages.extend(batch_languages)
                domains.extend(batch_domains)
                per_split[split] += topic_rows.num_rows
        LOGGER.info("%s: %d %s documents", split, per_split[split], args.source)
    if not languages:
        raise ValueError(f"No documents with source {args.source!r} in {args.splits}")

    # Documents per (language, domain), for each document and for the domain table.
    rows = len(sums.index)
    keys = list(sums.index)
    counts = sums.counts[:rows]
    domain_documents = np.array([counts[sums.index[key]] for key in zip(languages, domains)], dtype=np.int32)

    # Domain table: single-document domains pooled per language.
    label_columns = [f"{label_type}:{label}" for label_type in LABEL_TYPES for label in names[label_type]]
    table_rows: dict[str, list[Any]] = {"language": [], "domain": [], "documents": [], "domains": []}
    table_sums: list[np.ndarray] = []
    pooled: dict[str, list[Any]] = {}
    for key, row in zip(keys, range(rows)):
        language, domain = key
        if counts[row] == 1 and domain != NO_URL:
            entry = pooled.setdefault(language, [0, np.zeros(sums.sums.shape[1])])
            entry[0] += 1
            entry[1] += sums.sums[row]
            continue
        table_rows["language"].append(language)
        table_rows["domain"].append(domain)
        table_rows["documents"].append(int(counts[row]))
        table_rows["domains"].append(1)
        table_sums.append(sums.sums[row])
    for language, (number, values) in pooled.items():
        table_rows["language"].append(language)
        table_rows["domain"].append(SINGLE_DOCUMENT_DOMAINS)
        table_rows["documents"].append(number)
        table_rows["domains"].append(number)
        table_sums.append(values)
    matrix = np.vstack(table_sums)
    domain_table = pa.table({
        "language": pa.array(table_rows["language"]).dictionary_encode(),
        "domain": table_rows["domain"],
        "documents": pa.array(table_rows["documents"], type=pa.int32()),
        "domains": pa.array(table_rows["domains"], type=pa.int32()),
        **{name: pa.array(np.ascontiguousarray(matrix[:, i])) for i, name in enumerate(label_columns)},
    })
    if pc.sum(domain_table.column("documents")).as_py() != len(languages):
        raise ValueError("The domain table doesn't account for every document")

    document_table = pa.table({
        "language": pa.array(languages).dictionary_encode(),
        **{name: np.concatenate(parts) for name, parts in document_columns.items()},
        "domain_documents": domain_documents,
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(domain_table, outputs[0])
    pq.write_table(document_table, outputs[1])
    language_counts = Counter(languages)
    domains_per_language = Counter(language for language, domain in keys if domain != NO_URL)
    summary = {
        "topic_dataset": str(args.topic_dataset), "format_dataset": str(args.format_dataset),
        "splits": args.splits, "source": args.source, "max_batches": args.max_batches,
        "label_names": names, "documents": len(languages), "documents_per_split": dict(per_split),
        "domain_rows": domain_table.num_rows,
        "languages": {language: {"documents": language_counts[language],
                                 "domains": domains_per_language[language],
                                 "without_url": int(counts[sums.index[(language, NO_URL)]])
                                 if (language, NO_URL) in sums.index else 0}
                      for language in sorted(language_counts)},
    }
    outputs[2].write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d documents of %d languages (%d domain rows) to %s", len(languages), len(language_counts),
                domain_table.num_rows, args.output_dir)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the summary.

    Args:
        argv: Arguments to parse instead of ``sys.argv``.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summarise(parse_args(argv))


if __name__ == "__main__":
    main()
