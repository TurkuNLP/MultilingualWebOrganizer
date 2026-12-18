"""Build the per-item caches of the WO-mix evaluation notebooks for every checkpoint, in parallel.

The language notebooks (`notebooks/pretraining_evals_<language>.ipynb`) read each checkpoint's
per-item correctness from `<eval dir>/item_cache/<run>/<iteration>.npz`, built by
`pretraining_evals.build_item_cache` from the `--log_samples` files. Building them reads every
samples file (about 90 GB for all languages), which is slow over the sshfs mount, so this script
builds them where the files are, e.g. on a Roihu CPU node (`hpc/roihu/build_eval_item_caches.sh`).
A cache that is already current (same results files, tasks and measures) is left as it is, so a
notebook run afterwards only reads the caches.

Usage, from the repository root:
    python scripts/model_evaluation/build_eval_item_caches.py --workers 16
    python scripts/model_evaluation/build_eval_item_caches.py --languages fin,eus --workers 4
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

LOGGER = logging.getLogger("build_eval_item_caches")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "notebooks"))

from pretraining_evals import LANGUAGES, build_item_cache  # noqa: E402  (needs the path above)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", default=",".join(LANGUAGES),
                        help="Comma-separated language codes (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel processes (default: %(default)s)")
    return parser.parse_args()


def checkpoints(language_dir: Path, run: str) -> list[str]:
    """The run's evaluated checkpoints (iter_NNNN folders), in training order.

    Raises:
        FileNotFoundError: If the run has no evaluated checkpoints.
    """
    run_dir = language_dir / run
    found = sorted((p.name for p in run_dir.iterdir() if p.is_dir() and re.fullmatch(r"iter_\d+", p.name)),
                   key=lambda name: int(name.removeprefix("iter_"))) if run_dir.is_dir() else []
    if not found:
        raise FileNotFoundError(f"No evaluated checkpoints under {run_dir}")
    return found


def build_one(code: str, run: str, iteration: str) -> tuple[str, float]:
    """Build (or keep) one checkpoint's cache; returns its path and the seconds it took."""
    language = LANGUAGES[code]
    start = time.monotonic()
    path = build_item_cache(language.eval_dir(REPO), run, iteration, language.tasks)
    return str(path.relative_to(REPO)), time.monotonic() - start


def main() -> None:
    """Build every selected checkpoint's cache and fail if any build fails."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    codes = args.languages.split(",")
    unknown = [code for code in codes if code not in LANGUAGES]
    if unknown:
        raise ValueError(f"Unknown languages {unknown}; expected some of {list(LANGUAGES)}")
    jobs = [(code, run, iteration) for code in codes
            for run in (LANGUAGES[code].treatment, LANGUAGES[code].reference)
            for iteration in checkpoints(LANGUAGES[code].eval_dir(REPO), run)]
    LOGGER.info("%d checkpoints of %s, %d workers", len(jobs), ", ".join(codes), args.workers)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_one, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                path, seconds = future.result()
            except Exception as error:   # collect every failure, then fail below
                failures.append((job, error))
                LOGGER.error("%d/%d %s: %s: %s", done, len(jobs), "/".join(job), type(error).__name__, error)
                continue
            LOGGER.info("%d/%d %s (%.0f s)", done, len(jobs), path, seconds)
    if failures:
        raise SystemExit(f"{len(failures)} of {len(jobs)} caches failed, e.g. {'/'.join(failures[0][0])}: "
                         f"{failures[0][1]}")
    LOGGER.info("All %d caches are current.", len(jobs))


if __name__ == "__main__":
    main()
