"""Merge tokenized Megatron files (.bin/.idx pairs) into one, in the given order.

Megatron's ``--split`` takes each file's last documents for validation. A file so small that
its validation share is under one sample stops training: Megatron's helpers assert
``tokens_per_epoch > 1``, or the blended dataset gets a weight of 0. Merging such a file
into a larger one keeps its documents in training. Put the small file first: the
validation documents then stay the last ones of the larger file.

Writes ``<output>_text_document.{bin,idx}`` (the documents of the inputs, one after another)
and, with ``--labels``, ``--labels_output`` (the inputs' ``.labels.tsv`` lines in the same
order, for ``check_mixture_data.py``). The output is written to ``.partial`` files, read back
and checked against the inputs token for token, and only then renamed. Stops if an output
exists, if the inputs differ in index version or token type, or if a labels file does not
have one line per document.

Example::

    python scripts/data_processing/merge_megatron_files.py \\
        --inputs data/.../eus_Latn/noisy/10_1 data/.../eus_Latn/noisy/9_1 \\
        --output data/.../eus_Latn/noisy/10_1+9_1 \\
        --labels data/.../selection/eus_Latn/noisy/10_1.labels.tsv \\
                 data/.../selection/eus_Latn/noisy/9_1.labels.tsv \\
        --labels_output data/.../selection/eus_Latn/noisy/10_1+9_1.labels.tsv
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import struct
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

MAGIC = b"MMIDIDX\x00\x00"
SUFFIX = "_text_document"
# Megatron's token type codes (megatron/core/datasets/indexed_dataset.py, DType) -> bytes.
ITEM_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 4, 7: 8, 8: 2}


@dataclass
class Index:
    """The contents of a version 1 Megatron index file (not multimodal).

    Attributes:
        dtype_code: Megatron's code of the token type.
        lengths: Length in tokens of every sequence.
        pointers: Byte offset of every sequence in the .bin file.
        document_indices: Sequence index at which every document starts, then the sequence count.
    """

    dtype_code: int
    lengths: array
    pointers: array
    document_indices: array


def read_index(path: Path) -> Index:
    """Read a Megatron index file.

    Args:
        path: ``.idx`` file.

    Returns:
        Its contents.

    Raises:
        ValueError: If the file is not a complete version 1 index file.
    """
    data = path.read_bytes()
    header_size = len(MAGIC) + 8 + 1 + 8 + 8
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: not a Megatron index file")
    version, dtype_code, sequences, documents = struct.unpack("<QBQQ", data[len(MAGIC):header_size])
    if version != 1:
        raise ValueError(f"{path}: index version {version}, expected 1")
    if dtype_code not in ITEM_SIZES:
        raise ValueError(f"{path}: unknown token type code {dtype_code}")
    expected_size = header_size + 4 * sequences + 8 * sequences + 8 * documents
    if len(data) != expected_size:
        # A different size would mean a multimodal index (sequence modes) or a cut-off file.
        raise ValueError(f"{path}: {len(data)} bytes, expected {expected_size} for {sequences} sequences")
    lengths, pointers, document_indices = array("i"), array("q"), array("q")
    offset = header_size
    lengths.frombytes(data[offset:offset + 4 * sequences])
    offset += 4 * sequences
    pointers.frombytes(data[offset:offset + 8 * sequences])
    offset += 8 * sequences
    document_indices.frombytes(data[offset:offset + 8 * documents])
    if lengths.itemsize != 4 or pointers.itemsize != 8:
        raise RuntimeError("array('i') or array('q') has an unexpected size on this platform")
    return Index(dtype_code, lengths, pointers, document_indices)


def write_index(path: Path, index: Index) -> None:
    """Write a version 1 Megatron index file.

    Args:
        path: ``.idx`` file to write.
        index: Its contents.
    """
    with path.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<QBQQ", 1, index.dtype_code, len(index.lengths), len(index.document_indices)))
        fh.write(index.lengths.tobytes())
        fh.write(index.pointers.tobytes())
        fh.write(index.document_indices.tobytes())


def merge_indices(indices: Sequence[Index]) -> Index:
    """Merge index contents as Megatron's ``IndexedDatasetBuilder.add_index`` does.

    Args:
        indices: The inputs' index contents, in order.

    Returns:
        The index of their concatenation.

    Raises:
        ValueError: If the inputs have different token types.
    """
    codes = {index.dtype_code for index in indices}
    if len(codes) != 1:
        raise ValueError(f"The inputs have different token types: {sorted(codes)}")
    dtype_code = codes.pop()
    lengths, pointers, document_indices = array("i"), array("q"), array("q", [0])
    for index in indices:
        offset = len(lengths)
        lengths.extend(index.lengths)
        document_indices.extend(offset + d for d in index.document_indices[1:])
    item_size = ITEM_SIZES[dtype_code]
    position = 0
    for length in lengths:
        pointers.append(position)
        position += length * item_size
    return Index(dtype_code, lengths, pointers, document_indices)


def check_input(prefix: Path, index: Index) -> None:
    """Check that an input's pointers and .bin size agree with its lengths.

    Args:
        prefix: The input's path prefix.
        index: Its index contents.

    Raises:
        ValueError: If they disagree.
    """
    item_size = ITEM_SIZES[index.dtype_code]
    if index.document_indices[0] != 0 or index.document_indices[-1] != len(index.lengths):
        raise ValueError(f"{prefix}: document indices do not span the {len(index.lengths)} sequences")
    position = 0
    for i, (length, pointer) in enumerate(zip(index.lengths, index.pointers)):
        if pointer != position:
            raise ValueError(f"{prefix}: sequence {i} starts at byte {pointer}, expected {position}")
        position += length * item_size
    bin_size = Path(f"{prefix}{SUFFIX}.bin").stat().st_size
    if bin_size != position:
        raise ValueError(f"{prefix}{SUFFIX}.bin has {bin_size} bytes, its index {position}")


def file_digest(paths: Sequence[Path]) -> str:
    """Return the SHA-256 of the concatenation of files.

    Args:
        paths: Files, in order.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Arguments to parse, ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help=f"Path prefixes of the files to merge, in order (without {SUFFIX}.bin)")
    parser.add_argument("--output", type=Path, required=True, help=f"Path prefix of the merged file (without {SUFFIX}.bin)")
    parser.add_argument("--labels", type=Path, nargs="+", default=None,
                        help="The inputs' .labels.tsv files, in the same order")
    parser.add_argument("--labels_output", type=Path, default=None, help="Merged .labels.tsv file to write")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Merge the files and check the result.

    Args:
        argv: Command-line arguments, ``sys.argv[1:]`` if None.

    Raises:
        ValueError: If the inputs are inconsistent or an output exists.
        RuntimeError: If the merged output does not match the inputs.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if len(args.inputs) < 2:
        raise ValueError("Give at least two --inputs")
    if (args.labels is None) != (args.labels_output is None):
        raise ValueError("Give --labels and --labels_output together")
    if args.labels is not None and len(args.labels) != len(args.inputs):
        raise ValueError(f"{len(args.inputs)} --inputs but {len(args.labels)} --labels")

    out_bin = Path(f"{args.output}{SUFFIX}.bin")
    out_idx = Path(f"{args.output}{SUFFIX}.idx")
    outputs = [out_bin, out_idx] + ([args.labels_output] if args.labels_output is not None else [])
    for path in outputs:
        if path.exists():
            raise ValueError(f"{path} exists")

    indices = [read_index(Path(f"{prefix}{SUFFIX}.idx")) for prefix in args.inputs]
    for prefix, index in zip(args.inputs, indices):
        check_input(prefix, index)
        LOGGER.info("%s: %d documents, %d tokens", prefix, len(index.document_indices) - 1, sum(index.lengths))
    label_lines: list[list[str]] = []
    if args.labels is not None:
        for path, index in zip(args.labels, indices):
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            if len(lines) != len(index.lengths):
                raise ValueError(f"{path} has {len(lines)} lines, its index {len(index.lengths)} sequences")
            label_lines.append(lines)
    merged = merge_indices(indices)

    partial = {path: path.with_name(path.name + ".partial") for path in outputs}
    with partial[out_bin].open("wb") as out:
        for prefix in args.inputs:
            with Path(f"{prefix}{SUFFIX}.bin").open("rb") as fh:
                shutil.copyfileobj(fh, out, 1 << 20)
    write_index(partial[out_idx], merged)
    if args.labels_output is not None:
        with partial[args.labels_output].open("w", encoding="utf-8") as fh:
            for lines in label_lines:
                fh.writelines(lines)

    # Read the output back: its index must describe its .bin, and its tokens and documents
    # must be the inputs' in order.
    check = read_index(partial[out_idx])
    if (check.lengths != merged.lengths or check.pointers != merged.pointers
            or check.document_indices != merged.document_indices or check.dtype_code != merged.dtype_code):
        raise RuntimeError(f"{partial[out_idx]} does not read back as written")
    item_size = ITEM_SIZES[merged.dtype_code]
    if partial[out_bin].stat().st_size != sum(merged.lengths) * item_size:
        raise RuntimeError(f"{partial[out_bin]} size does not match the merged index")
    if file_digest([partial[out_bin]]) != file_digest([Path(f"{p}{SUFFIX}.bin") for p in args.inputs]):
        raise RuntimeError(f"{partial[out_bin]} is not the concatenation of the inputs")
    expected_documents = sum(len(index.document_indices) - 1 for index in indices)
    if len(merged.document_indices) - 1 != expected_documents:
        raise RuntimeError(f"Merged index has {len(merged.document_indices) - 1} documents, expected {expected_documents}")
    if args.labels_output is not None:
        with partial[args.labels_output].open(encoding="utf-8") as fh:
            written = sum(1 for _ in fh)
        if written != len(merged.lengths):
            raise RuntimeError(f"{partial[args.labels_output]} has {written} lines, expected {len(merged.lengths)}")

    for path, tmp in partial.items():
        tmp.rename(path)
    LOGGER.info("Wrote %s: %d documents, %d tokens", args.output, expected_documents, sum(merged.lengths))


if __name__ == "__main__":
    main()
