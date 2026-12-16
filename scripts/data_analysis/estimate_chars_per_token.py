"""Estimate the characters per training-tokenizer token of a language's mixture selection.

``compute_mixture.py`` turns its token budget into characters with one ``--chars_per_token``
ratio. This script estimates that ratio from a sample: the first ``--documents_per_file``
documents of every classifier output file of the language, tokenized as Megatron's
``preprocess_data.py`` tokenizes them for training (with the tokenizer's special tokens and
one end-of-document token per document, as with ``--append-eod``).

Every file's sample stands for the whole file: its characters and tokens are scaled up by
the file's characters (from ``label_proportions.py``) over the sample's characters. With
``--mixture``, each document is also weighted by its pair's selection probability, so the
ratio is that of the expected selection rather than of the whole corpus. The selection
probabilities hardly depend on the ratio itself (only through the one-epoch caps), so a
mixture computed with a first estimate is good enough to weight the second one.

The first documents of a file need not have the file's mix of topic x format pairs: in the
Finnish files, the first 20,000 documents of the ``<bucket>_1`` files have a selection rate
of 0.2-0.4 under a mixture whose rate over the corpus is 0.55, so with few files (10
Finnish, 15 Hungarian), the expected selection in characters misses the mixture's planned
one by 15-25%, and the log warns. The ratio is much less affected, as a wrong pair mix
moves characters and tokens alike. As a cross-check, with ``--mixture`` the script also
estimates the ratios by pair: the ratio of each pair's sampled documents, weighted by the
pair's characters in the corpus (``corpus_chars_per_token_by_pair``) or in the selection
(``selection_chars_per_token_by_pair``), both exact from the mixture. Pairs with fewer than
``--min_pair_characters`` sampled characters get the ratio of the whole sample; the share
of characters that do is reported. Against the tokenized German and Spanish mixtures
(realized 4.394 and 3.960), the file-head selection ratio was 0.5% and 0.1% low and the
by-pair ratio 1.6% and 1.3% high (1,000 documents per file, 156 and 160 files); with
Finnish and Hungarian mixtures, the by-pair ratio was 1.4-1.6% above the file-head one, as
in German and Spanish. Use the file-head selection ratio (``selection_chars_per_token``).

Writes a JSON file with the ratio of the corpus, of the selection (with ``--mixture``) and of
each quality bucket.

Example::

    python scripts/data_analysis/estimate_chars_per_token.py \\
        --input_dir results/classifier_predictions/mmbert-1/hplt-4.0-clean/spa_Latn \\
        --proportions results/statistics/classifier_label_proportions/hplt-4.0-clean/spa_Latn.json \\
        --mixture results/mixtures/hplt-4.0-clean/spa_Latn/both.json \\
        --output results/mixtures/hplt-4.0-clean/spa_Latn/chars_per_token.json

For a corpus of several collections, give one ``--input_dir`` and ``--proportions`` per
collection, in the same order (e.g. ``--input_dir .../hplt-4.0-clean/eus_Latn
.../hplt-4.0-noisy/eus_Latn --proportions .../hplt-4.0-clean/eus_Latn.json
.../hplt-4.0-noisy/eus_Latn.json``); the result then also has an entry per collection.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

# The zstandard reader of the HPLT sampler, so the input is read like in the other scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_processing"))
from sample_hplt_by_quality import open_zst, zstd_backend  # noqa: E402

LOGGER = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Arguments to parse, ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", type=Path, nargs="+", required=True,
                        help="Directory of the language's classifier output files (*.jsonl.zst); several for a "
                             "corpus of several collections (e.g. clean and noisy), with --proportions in the "
                             "same order")
    parser.add_argument("--proportions", type=Path, nargs="+", required=True,
                        help="JSON output of label_proportions.py for the language (characters per file)")
    parser.add_argument("--mixture", type=Path, default=None,
                        help="JSON output of compute_mixture.py; weights documents by selection probability")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write the estimate to")
    parser.add_argument("--documents_per_file", type=int, default=1000, help="Documents sampled per file")
    parser.add_argument("--tokenizer", default="openeurollm/tokenizer-256k", help="Training tokenizer")
    parser.add_argument("--batch_size", type=int, default=500, help="Documents per tokenizer call")
    parser.add_argument("--min_pair_characters", type=float, default=1e5,
                        help="Sampled characters a pair needs for its own ratio in the by-pair estimates")
    return parser.parse_args(argv)


def by_pair_ratio(sample: dict[tuple[str, str], list[float]], weights: dict[tuple[str, str], float],
                  min_characters: float) -> tuple[float, float]:
    """Estimate characters per token from per-pair ratios and exact per-pair characters.

    Args:
        sample: Sampled [characters, tokens] per (topic, format) pair, unscaled.
        weights: Characters per pair to estimate the ratio of (in the corpus or the selection).
        min_characters: Sampled characters a pair needs for its own ratio; pairs with fewer
            get the ratio of the whole sample.

    Returns:
        The ratio, and the share of the weighted characters that got the sample's ratio.

    Raises:
        ValueError: If the weights are all zero or the sample has no tokens.
    """
    sample_characters = sum(c for c, _ in sample.values())
    sample_tokens = sum(t for _, t in sample.values())
    total = sum(weights.values())
    if total <= 0 or sample_tokens <= 0:
        raise ValueError("No characters to weight or no sampled tokens")
    tokens = 0.0
    fallback = 0.0
    for pair, characters in weights.items():
        if characters == 0:
            continue
        pair_characters, pair_tokens = sample.get(pair, (0.0, 0.0))
        if pair_characters < min_characters:
            fallback += characters
            tokens += characters * sample_tokens / sample_characters
        else:
            tokens += characters * pair_tokens / pair_characters
    return total / tokens, fallback / total


def load_probabilities(path: Path) -> dict[tuple[str, str], float]:
    """Load the selection probability of every topic x format pair of a mixture.

    Args:
        path: JSON output of ``compute_mixture.py``.

    Returns:
        The selection probability per (topic, format) pair, i.e. the expected number of
        copies of a document (above 1 with repetition).

    Raises:
        ValueError: If a probability is negative or above the mixture's ``max_epochs``.
    """
    mixture = json.loads(path.read_text(encoding="utf-8"))
    max_epochs = mixture["settings"]["max_epochs"]
    probabilities = {}
    for pair in mixture["pairs"]:
        p = pair["selection_probability"]
        if not 0.0 <= p <= max_epochs * (1 + 1e-9):
            raise ValueError(f"{path}: selection probability {p} of {pair['topic']} x {pair['format']} "
                             f"is outside [0, max_epochs = {max_epochs}]")
        probabilities[(pair["topic"], pair["format"])] = p
    return probabilities


def read_head(path: Path, limit: int) -> list[dict[str, Any]]:
    """Read the first documents of a classifier output file.

    Args:
        path: ``.jsonl.zst`` file with ``text``, ``topic`` and ``format`` fields.
        limit: Number of documents to read.

    Returns:
        The documents, ``limit`` of them unless the file is shorter.

    Raises:
        ValueError: If a line is not valid JSON or lacks a field.
    """
    documents = []
    with open_zst(path) as handle:
        for number, line in enumerate(handle, start=1):
            try:
                doc = json.loads(line)
                documents.append({"text": doc["text"], "topic": doc["topic"], "format": doc["format"]})
            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(f"{path}, line {number}: {error!r}") from error
            if len(documents) == limit:
                break
    return documents


def main(argv: Sequence[str] | None = None) -> None:
    """Estimate the ratio and write it to ``--output``.

    Args:
        argv: Command-line arguments, ``sys.argv[1:]`` if None.

    Raises:
        ValueError: If the files differ from those of the label proportions, a file is
            empty, or a document's pair is not in the mixture.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if len(args.input_dir) != len(args.proportions):
        raise ValueError(f"{len(args.input_dir)} --input_dir but {len(args.proportions)} --proportions")
    if len(set(args.input_dir)) != len(args.input_dir):
        raise ValueError("An --input_dir is given twice")
    # (input directory, file name, characters of the file) of every file, in directory order,
    # then in bucket, part order.
    inputs: list[tuple[Path, str, int]] = []
    for input_dir, proportions_path in zip(args.input_dir, args.proportions):
        proportions = json.loads(proportions_path.read_text(encoding="utf-8"))
        file_characters = {name: info["characters"] for name, info in proportions["files"].items()}
        on_disk = {path.name for path in input_dir.glob("*.jsonl.zst")}
        if on_disk != set(file_characters):
            raise ValueError(f"The files in {input_dir} differ from those in {proportions_path}: "
                             f"only on disk {sorted(on_disk - set(file_characters))}, "
                             f"only in proportions {sorted(set(file_characters) - on_disk)}")
        for name in sorted(file_characters,
                           key=lambda n: [int(x) for x in n.removesuffix(".jsonl.zst").split("_")]):
            inputs.append((input_dir, name, file_characters[name]))
    probabilities = load_probabilities(args.mixture) if args.mixture is not None else None
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    LOGGER.info("Tokenizer %s, zstandard backend: %s", args.tokenizer, zstd_backend())

    # Estimated [characters, tokens] of the corpus and of the expected selection, overall, per
    # quality bucket (the file name's prefix) and, with several input directories, per
    # directory (named by its parent, e.g. hplt-4.0-noisy).
    corpus: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    selection: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    # Sampled [characters, tokens] per (topic, format) pair, unscaled, for the by-pair estimates.
    pair_sample: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    sampled = 0
    start = time.monotonic()
    several = len(args.input_dir) > 1
    for number, (input_dir, name, characters_of_file) in enumerate(inputs, start=1):
        documents = read_head(input_dir / name, args.documents_per_file)
        if not documents:
            raise ValueError(f"{input_dir / name} has no documents")
        counts = []
        for i in range(0, len(documents), args.batch_size):
            batch = documents[i:i + args.batch_size]
            ids = tokenizer([d["text"] for d in batch])["input_ids"]
            # +1: the end-of-document token of preprocess_data.py --append-eod.
            counts.extend(len(x) + 1 for x in ids)
        sample_characters = sum(len(d["text"]) for d in documents)
        scale = characters_of_file / sample_characters
        keys = ["all", f"bucket {name.split('_')[0]}"]
        if several:
            keys.append(f"input {input_dir.parent.name}")
        for doc, tokens in zip(documents, counts):
            characters = len(doc["text"])
            for key in keys:
                corpus[key][0] += scale * characters
                corpus[key][1] += scale * tokens
            pair_sample[(doc["topic"], doc["format"])][0] += characters
            pair_sample[(doc["topic"], doc["format"])][1] += tokens
            if probabilities is not None:
                pair = (doc["topic"], doc["format"])
                if pair not in probabilities:
                    raise ValueError(f"{input_dir / name}: pair {pair} is not in {args.mixture}")
                for key in keys:
                    selection[key][0] += scale * probabilities[pair] * characters
                    selection[key][1] += scale * probabilities[pair] * tokens
        sampled += len(documents)
        if number % 10 == 0 or number == len(inputs):
            LOGGER.info("File %d/%d (%s), %d documents, %.0f s", number, len(inputs), input_dir / name, sampled,
                        time.monotonic() - start)

    def ratios(totals: dict[str, list[float]]) -> dict[str, float]:
        return {key: c / t for key, (c, t) in sorted(totals.items()) if t > 0}

    result: dict[str, Any] = {
        # One directory as a string, as before; several as a list.
        "input_dir": [str(d) for d in args.input_dir] if several else str(args.input_dir[0]),
        "proportions": [str(p) for p in args.proportions] if several else str(args.proportions[0]),
        "mixture": str(args.mixture) if args.mixture is not None else None,
        "tokenizer": args.tokenizer,
        "documents_per_file": args.documents_per_file,
        "files": len(inputs),
        "sampled_documents": sampled,
        "corpus_chars_per_token": ratios(corpus),
        "corpus_tokens_estimate": corpus["all"][1],
    }
    LOGGER.info("Corpus: %.4f chars/token, about %.4g tokens", corpus["all"][0] / corpus["all"][1],
                corpus["all"][1])
    if probabilities is not None:
        result["selection_chars_per_token"] = ratios(selection)
        result["selection_characters_estimate"] = selection["all"][0]
        result["selection_tokens_estimate"] = selection["all"][1]
        LOGGER.info("Selection: %.4f chars/token (%.4g characters, %.4g tokens)",
                    selection["all"][0] / selection["all"][1], selection["all"][0], selection["all"][1])

        # The by-pair estimates, weighted by the mixture's exact characters per pair.
        mixture = json.loads(args.mixture.read_text(encoding="utf-8"))
        corpus_weights = {(p["topic"], p["format"]): p["characters"] for p in mixture["pairs"]}
        selection_weights = {(p["topic"], p["format"]): p["selected_characters"] for p in mixture["pairs"]}
        sample = {pair: (c, t) for pair, (c, t) in pair_sample.items()}
        corpus_ratio, corpus_fallback = by_pair_ratio(sample, corpus_weights, args.min_pair_characters)
        selection_ratio, selection_fallback = by_pair_ratio(sample, selection_weights, args.min_pair_characters)
        planned = mixture["settings"]["selected_characters"]
        result["corpus_chars_per_token_by_pair"] = corpus_ratio
        result["corpus_by_pair_fallback_share"] = corpus_fallback
        result["selection_chars_per_token_by_pair"] = selection_ratio
        result["selection_by_pair_fallback_share"] = selection_fallback
        result["min_pair_characters"] = args.min_pair_characters
        result["planned_selection_characters"] = planned
        LOGGER.info("By pair: corpus %.4f chars/token (%.1f%% of characters from pairs with the sample's ratio), "
                    "selection %.4f chars/token (%.1f%%)", corpus_ratio, 100 * corpus_fallback,
                    selection_ratio, 100 * selection_fallback)
        difference = selection["all"][0] / planned - 1
        if abs(difference) > 0.05:
            LOGGER.warning("The sample's expected selection, %.4g characters, is %+.1f%% from the mixture's "
                           "planned %.4g: the file heads do not have the files' pair mix. Check the "
                           "selection ratio against the by-pair one (usually ~1.5%% higher).",
                           selection["all"][0], 100 * difference, planned)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
