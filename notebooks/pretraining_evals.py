"""Shared configuration and helpers for the WO-mix downstream-evaluation notebooks.

Used by `pretraining_evals_<language>.ipynb` (one language, optimized mix vs baseline mix) and
`pretraining_evals_comparison.ipynb` (all languages, relative measures only).

**Adding a language** (see also the comparison notebook's introduction):
1. Add its tasks to `hpc/roihu/eval_pretrained_lm.sh` and evaluate both runs at every checkpoint.
2. Add a `Language` entry to `LANGUAGES` below, with the training script's TRAIN_TOKENS and
   GLOBAL_BATCH_SIZE and the experiment folder of its runs (`0.4B-WO-mix`, `0.1B-WO-mix`). Each
   task names its cross-language `family`, so the comparison notebook can line up e.g. HellaSwag
   (Okapi) with GoldenSwag (FIN-bench v2).
3. Copy a language notebook, set `LANGUAGE`, run it (it builds the item cache and writes
   `results/evals/pretraining/<experiment>/<code>/analysis/summary.json`), then rewrite its static
   summary cell.
4. Re-run the comparison notebook; it picks up every language with a `summary.json`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Training recipe shared by every run (LUMI `train-<size>-<run>.sh`): TRAIN_ITERS is TRAIN_TOKENS /
# (SEQ_LENGTH * GLOBAL_BATCH_SIZE) rounded up, and the WSD cooldown covers the last
# TRAIN_ITERS * 1/5 iterations (bash integer arithmetic, so rounded down). GLOBAL_BATCH_SIZE and
# TRAIN_TOKENS differ between experiments, so they are set per language in LANGUAGES.
SEQ_LENGTH = 4096
COOLDOWN_FRACTION = (1, 5)

# Folders relative to the repository root; each experiment (e.g. 0.4B-WO-mix) is a subfolder.
EVALS_DIR = Path("results/evals/pretraining")
MODELS_DIR = Path("results/models/pretraining")
# Reports of the mixture builder (scripts/data_processing/compute_mixture.py), written on LUMI under
# results/mixtures/<dataset>/<language>/<mix>.json and copied to the same path on Roihu.
MIXTURES_DIR = Path("results/mixtures")

# Output subdirectory -> expected shots. The suites of hpc/roihu/eval_pretrained_lm.sh: main
# (fewshot5, zeroshot), extra (tasks added later) and noleak (copies of the 5-shot tasks that drew
# few-shot examples from the split they evaluate, with the item left out of its own examples).
SETTINGS = {"fewshot5": 5, "zeroshot": 0, "fewshot5_extra": 5, "zeroshot_extra": 0, "fewshot5_noleak": 5}

# What each task family tests; display order of the families in cross-language tables.
FAMILIES = {
    "HellaSwag": "commonsense sentence completion",
    "ARC-Challenge": "grade-school science questions",
    "XNLI": "3-way natural language inference",
    "Belebele": "reading comprehension, answer given as a letter",
    "Global PIQA": "physical commonsense; only about 100 items",
    "MMLU (cloze)": "knowledge, 57 subjects, scored on the answer text (Global MMLU; Okapi MMLU for Hungarian and Basque)",
    "INCLUDE (cloze)": "regional knowledge from local exams, scored on the answer text",
    "MultiBLiMP": "grammatical vs ungrammatical sentence (minimal pairs)",
    "LAMBADA": "predicting the last word of a passage",
    "XStoryCloze": "choosing the right ending of a four-sentence story",
}

# Kinds of ability the task families test, to group the cross-language results (comparison
# notebook, section 6). The groups were defined after the first results were seen, so they describe
# patterns; they are not pre-registered hypotheses. Display order of the groups.
TASK_GROUPS: dict[str, tuple[str, ...]] = {
    "Everyday commonsense": ("HellaSwag", "Global PIQA"),
    "Science and knowledge": ("ARC-Challenge", "MMLU (cloze)", "INCLUDE (cloze)"),
    "Narrative text": ("LAMBADA", "XStoryCloze"),
    "Language understanding": ("XNLI", "Belebele"),
    "Grammar": ("MultiBLiMP",),
}

# What the model scores to answer. Letter-answer tasks score only the answer letter and sit near
# chance at these model sizes, so a group's mixed result can come from the format, not the content.
# Where a benchmark was run both ways (MMLU, INCLUDE), only the cloze version is used (user decision,
# 2026-12-18); the letter versions' results stay on disk but are not part of any analysis.
ANSWER_FORMATS: dict[str, str] = {
    "HellaSwag": "answer text",
    "ARC-Challenge": "answer text",
    "XNLI": "answer text",
    "Belebele": "letter",
    "Global PIQA": "answer text",
    "MMLU (cloze)": "answer text",
    "INCLUDE (cloze)": "answer text",
    "MultiBLiMP": "sentence pair",
    "LAMBADA": "last word",
    "XStoryCloze": "answer text",
}

if sorted(family for group in TASK_GROUPS.values() for family in group) != sorted(FAMILIES):
    raise ValueError("TASK_GROUPS must put every family of FAMILIES in exactly one group")
if set(ANSWER_FORMATS) != set(FAMILIES):
    raise ValueError("ANSWER_FORMATS must give the answer format of every family in FAMILIES")


@dataclass(frozen=True)
class Task:
    """One evaluated task and the measure reported for it.

    Attributes:
        family: Cross-language task identity, a key of `FAMILIES` (GoldenSwag is "HellaSwag").
        label: Display name in the language's own notebook.
        name: lm-eval task or group name.
        setting: Output subdirectory, a key of `SETTINGS` (e.g. "fewshot5", "fewshot5_noleak").
        metric: Primary measure ("acc" or "acc_norm").
        source: Short description of the dataset version, shown in the task table.
        multiple_choice: False for LAMBADA, whose chance level is taken as 0.
        prompt_variants: True when the group's subtasks are prompt variants of the same items
            (FIN-bench v2: p0-p4). An item's score is then its mean over the prompts, so the
            five correlated answers count as one item in every test.
        copies: How many times the test split holds every question, as consecutive blocks in the
            same order (checked on the dataset's question ID, `doc["id"]`). An item is then a
            question, its score the mean over its copies, so the copies count once in every test.
            FIN-bench v2 ARC-Challenge has 2: its Hub repo holds two translation files
            (ARC-C-fi-HT and ARC-C-fi-HTv1), both loaded as the test split, so lm-eval scores
            2 × 1,172 rows; 678 pairs are identical, 494 differ in wording.
    """

    family: str
    label: str
    name: str
    setting: str
    metric: str
    source: str
    multiple_choice: bool = True
    prompt_variants: bool = False
    copies: int = 1

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown task family {self.family!r}; add it to FAMILIES")
        if self.setting not in SETTINGS:
            raise ValueError(f"Unknown setting {self.setting!r}; expected one of {sorted(SETTINGS)}")
        if self.copies < 1:
            raise ValueError(f"{self.name}: copies must be at least 1, got {self.copies}")


@dataclass(frozen=True)
class Language:
    """One language's pair of runs, training setup and task list.

    Attributes:
        code: Language code used in output folders and the eval script ("deu").
        name: Display name ("German").
        train_tokens: Training tokens of both runs (TRAIN_TOKENS of the training script), None
            until the runs are configured.
        tasks: Evaluated tasks, in display order.
        experiment: Folder of the runs under `MODELS_DIR` and of their evaluations under
            `EVALS_DIR`; starts with the model size ("0.4B-WO-mix").
        global_batch_size: Sequences per iteration (GLOBAL_BATCH_SIZE of the training script).
        data: Corpus both runs draw from, shown in the comparison notebook.
        mixture: The optimized mix's report from the mixture builder, as a path under
            `MIXTURES_DIR` without ".json" (the mix whose `.tokens.json` exists on LUMI, i.e. the
            one that was tokenized and trained on); None if not recorded.
    """

    code: str
    name: str
    train_tokens: int | None
    tasks: tuple[Task, ...]
    experiment: str = "0.4B-WO-mix"
    global_batch_size: int = 512
    data: str = "HPLT 4.0 clean"
    mixture: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"\d+(\.\d+)?[MB]-.+", self.experiment):
            raise ValueError(f"{self.name}: experiment {self.experiment!r} must start with the model size, "
                             f"e.g. 0.4B-WO-mix")

    @property
    def model_size(self) -> str:
        """Parameter count as written in the experiment folder ("0.4B")."""
        return self.experiment.split("-", 1)[0]

    @property
    def treatment(self) -> str:
        """Run trained on the WebOrganizer mix."""
        return f"{self.code}_Latn"

    @property
    def reference(self) -> str:
        """Baseline run on the natural distribution of `data`."""
        return f"{self.code}_Latn_base"

    @property
    def tokens_per_iteration(self) -> int:
        """Training tokens per iteration (SEQ_LENGTH * GLOBAL_BATCH_SIZE)."""
        return SEQ_LENGTH * self.global_batch_size

    def eval_dir(self, repo: Path) -> Path:
        """Evaluation outputs of both runs, `<repo>/results/evals/pretraining/<experiment>/<code>`."""
        return repo / EVALS_DIR / self.experiment / self.code

    def models_dir(self, repo: Path) -> Path:
        """Folder holding both runs' checkpoints, `<repo>/results/models/pretraining/<experiment>`."""
        return repo / MODELS_DIR / self.experiment

    def mixture_report(self, repo: Path) -> Path:
        """The optimized mix's mixture report, `<repo>/results/mixtures/<mixture>.json`."""
        if self.mixture is None:
            raise ValueError(f"{self.name}: no mixture report recorded in pretraining_evals.LANGUAGES")
        return repo / MIXTURES_DIR / f"{self.mixture}.json"

    @property
    def final_iteration(self) -> int:
        """Last training iteration, as computed by the training script."""
        if self.train_tokens is None:
            raise ValueError(f"{self.name}: set train_tokens in pretraining_evals.LANGUAGES first")
        return -(-self.train_tokens // self.tokens_per_iteration)

    @property
    def cooldown_start(self) -> int:
        """First iteration of the WSD learning-rate cooldown."""
        numerator, denominator = COOLDOWN_FRACTION
        return self.final_iteration - self.final_iteration * numerator // denominator

    @property
    def final_checkpoint(self) -> str:
        """Folder name of the final checkpoint, e.g. iter_0047684."""
        return f"iter_{self.final_iteration:07d}"


def _okapi(iso2: str) -> tuple[Task, Task]:
    """Okapi's machine-translated HellaSwag and ARC-Challenge for a two-letter language code."""
    return (
        Task("HellaSwag", "HellaSwag", f"hellaswag_{iso2}", "fewshot5", "acc_norm", "Okapi, machine-translated"),
        Task("ARC-Challenge", "ARC-Challenge", f"arc_{iso2}", "fewshot5", "acc_norm", "Okapi, machine-translated"),
    )


def _belebele_piqa(flores: str, piqa: str) -> tuple[Task, Task]:
    """Belebele (FLORES code, e.g. deu_Latn) and Global PIQA parallel cloze (e.g. deu_latn).

    Global PIQA is the `_noleak` copy: lm-eval's config draws the few-shot examples from the test
    split without setting `fewshot_split`, so 10 of its items saw themselves among their examples
    (scripts/model_evaluation/lm_eval_tasks/README.md).
    """
    return (
        Task("Belebele", "Belebele", f"belebele_{flores}", "fewshot5", "acc", "letter answer"),
        Task("Global PIQA", "Global PIQA", f"global_piqa_parallel_cloze_{piqa}_noleak", "fewshot5_noleak", "acc_norm",
             "parallel, cloze"),
    )


def _german_spanish(code: str, iso2: str, piqa: str, include: str) -> tuple[Task, ...]:
    """The nine tasks shared by German and Spanish."""
    return (
        *_okapi(iso2),
        Task("XNLI", "XNLI", f"xnli_{iso2}", "fewshot5", "acc", "validation split"),
        *_belebele_piqa(f"{code}_Latn", piqa),
        Task("MMLU (cloze)", "Global MMLU (cloze)", f"global_mmlu_full_{iso2}_cloze", "fewshot5_extra", "acc_norm",
             "full, 57 subjects, cloze (4 items with an empty option left out)"),
        _include(include),
        Task("MultiBLiMP", "MultiBLiMP", f"multiblimp_{code}", "zeroshot", "acc", "minimal pairs"),
        Task("LAMBADA", "LAMBADA", f"lambada_openai_mt_{iso2}", "zeroshot", "acc", "machine-translated",
             multiple_choice=False),
    )


def _okapi_mmlu(iso2: str) -> Task:
    """Okapi's machine-translated MMLU as cloze: the MMLU of languages without Global MMLU.

    The letter version (`m_mmlu_{iso2}`) was also evaluated but is not used.
    """
    return Task("MMLU (cloze)", "Okapi MMLU (cloze)", f"m_mmlu_{iso2}_cloze", "fewshot5_extra", "acc_norm",
                "Okapi, machine-translated, 57 subjects, cloze")


def _include(language: str) -> Task:
    """INCLUDE-44 base as cloze (5-shot drawn from the test split, item left out).

    The letter version (the `_noleak` copy of lm-eval's config, setting `fewshot5_noleak`) was also
    evaluated but is not used.
    """
    return Task("INCLUDE (cloze)", "INCLUDE (cloze)", f"include_base_44_{language}_cloze", "fewshot5_extra",
                "acc_norm", "INCLUDE-44, cloze")


LANGUAGES: dict[str, Language] = {   # fixed order: also the colour order of the comparison notebook
    "deu": Language("deu", "German", 100_000_000_000, _german_spanish("deu", "de", "deu_latn", "german"),
                    mixture="hplt-4.0-clean/deu_Latn/both"),
    "spa": Language("spa", "Spanish", 100_000_000_000, (
        *_german_spanish("spa", "es", "spa_latn_spai", "spanish"),
        Task("XStoryCloze", "XStoryCloze", "xstorycloze_es", "zeroshot_extra", "acc", "story endings"),
    ), mixture="hplt-4.0-clean/spa_Latn/both"),
    "hun": Language("hun", "Hungarian", 100_000_000_000, (
        *_okapi("hu"),
        *_belebele_piqa("hun_Latn", "hun_latn"),
        _okapi_mmlu("hu"),
        _include("hungarian"),
        Task("MultiBLiMP", "MultiBLiMP", "multiblimp_hun", "zeroshot", "acc", "minimal pairs"),
    ), mixture="hplt-4.0-clean/hun_Latn/both-100B-e6"),
    "fin": Language("fin", "Finnish", 50_000_000_000, (
        # The `_noleak` copies of FIN-bench v2 (few-shot examples drawn from the evaluated split,
        # with the item left out; see scripts/model_evaluation/lm_eval_tasks/README.md).
        Task("HellaSwag", "GoldenSwag", "group_goldenswag_multi_cf_fbv2_noleak", "fewshot5_noleak", "acc_norm",
             "FIN-bench v2, human-translated, cloze, 5 prompts", prompt_variants=True),
        Task("ARC-Challenge", "ARC-Challenge", "group_arc_challenge_fi_multi_cf_fbv2_noleak", "fewshot5_noleak",
             "acc_norm", "FIN-bench v2, human-translated (2 versions), cloze, 5 prompts", prompt_variants=True,
             copies=2),
        *_belebele_piqa("fin_Latn", "fin_latn"),
        _include("finnish"),
        Task("MultiBLiMP", "MultiBLiMP", "multiblimp_fin", "zeroshot", "acc", "minimal pairs"),
    ), mixture="hplt-4.0-clean/fin_Latn/both-50B-e6"),
    # Basque is a smaller experiment: a 0.1B model on 2B tokens of clean+noisy data (LUMI
    # `train-0.1B-eus_Latn.sh`), so 3,815 iterations of 128 sequences, cooldown from 3,052.
    "eus": Language("eus", "Basque", 2_000_000_000, (
        *_okapi("eu"),
        Task("XNLI", "XNLI", "xnli_eu", "fewshot5", "acc", "HiTZ, test split"),
        *_belebele_piqa("eus_Latn", "eus_latn"),
        _okapi_mmlu("eu"),
        _include("basque"),
        Task("MultiBLiMP", "MultiBLiMP", "multiblimp_eus", "zeroshot", "acc", "minimal pairs"),
        Task("XStoryCloze", "XStoryCloze", "xstorycloze_eu", "zeroshot", "acc", "story endings"),
    ), experiment="0.1B-WO-mix", global_batch_size=128, data="HPLT 4.0 clean+noisy",
       mixture="hplt-4.0-clean-noisy/eus_Latn/both-2B-e6"),
}


# ---- lm-eval results ---------------------------------------------------------------------------

def leaf_tasks(results: dict, name: str) -> list[str]:
    """Expand a group name into its leaf tasks (a plain task returns itself).

    Args:
        results: A loaded lm-eval results JSON.
        name: Task or group name.

    Returns:
        The leaf task names, in lm-eval's order.
    """
    children = results.get("group_subtasks", {}).get(name)
    if not children:
        return [name]
    return [leaf for child in children for leaf in leaf_tasks(results, child)]


def results_path(language_dir: Path, run: str, iteration: str, setting: str) -> Path:
    """Return the single results JSON of a checkpoint and setting.

    Args:
        language_dir: The language's evaluation folder, `Language.eval_dir(repo)`.
        run: Run name, e.g. deu_Latn.
        iteration: Checkpoint folder, e.g. iter_0047684.
        setting: "fewshot5" or "zeroshot".

    Returns:
        Path of the results JSON.

    Raises:
        FileNotFoundError: If there is not exactly one results JSON.
    """
    directory = language_dir / run / iteration / setting
    files = sorted(directory.glob("*/results_*.json"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected exactly one results_*.json under {directory}, found {len(files)}: {files}")
    return files[0]


def results_stamp(path: Path) -> str:
    """The time stamp lm-eval put in a results file name, shared by its sample files."""
    match = re.fullmatch(r"results_(.+)\.json", path.name)
    if match is None:
        raise ValueError(f"Unexpected results file name {path}")
    return match.group(1)


def load_checked_results(path: Path, setting: str) -> dict:
    """Load an lm-eval results JSON, failing on LIMIT test runs and unexpected shot counts.

    Args:
        path: Results JSON.
        setting: "fewshot5" or "zeroshot", which fixes the expected number of shots.

    Returns:
        The results, with the path added under "_path".
    """
    results = json.loads(path.read_text(encoding="utf-8"))
    if results["config"].get("limit") is not None:
        raise ValueError(f"{path} is a LIMIT={results['config']['limit']} test run, not a full evaluation")
    expected = SETTINGS[setting]
    wrong = {t: n for t, n in results["n-shot"].items() if n != expected}
    if wrong:
        raise ValueError(f"{path}: tasks with other than {expected} shots: {wrong}")
    results["_path"] = path
    return results


# ---- Items ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ItemUnits:
    """How a task's rows (one per leaf task and document) map to the items that are tested.

    Rows must be sorted by (leaf, doc_id). For prompt-variant tasks every leaf holds the same
    documents, so the rows reshape to (prompts, documents) and an item's score is the mean over
    its prompts; otherwise every row is an item. When the test split holds every question
    several times (`Task.copies`), each leaf's documents are that many consecutive blocks of the
    same questions, so the rows reshape to (prompts, copies, questions) and an item is a question,
    averaged over its prompts and copies. Every item has the same number of rows, so the mean over
    items equals lm-eval's mean over rows.

    Attributes:
        n_rows: Number of rows.
        n_prompts: Prompt variants per item (1 unless the task has prompt variants).
        n_copies: Copies of every question in the test split (1 unless `Task.copies` is larger).
    """

    n_rows: int
    n_prompts: int
    n_copies: int = 1

    @property
    def n_items(self) -> int:
        """Number of items (questions) tested."""
        return self.n_rows // (self.n_prompts * self.n_copies)

    def aggregate(self, values: np.ndarray) -> np.ndarray:
        """Average rows over prompt variants and question copies.

        Args:
            values: Array whose last axis is the rows, in (leaf, doc_id) order.

        Returns:
            Array whose last axis is the items.
        """
        if values.shape[-1] != self.n_rows:
            raise ValueError(f"Expected {self.n_rows} rows, got {values.shape[-1]}")
        if self.n_prompts == 1 and self.n_copies == 1:
            return values
        shape = (*values.shape[:-1], self.n_prompts, self.n_copies, self.n_items)
        return values.reshape(shape).mean(axis=(-3, -2))


def question_id(task: Task, record: dict) -> str:
    """The dataset's question ID (`doc["id"]`) of a samples record, needed only when `task.copies` > 1.

    Args:
        task: The task the record belongs to.
        record: One line of a `samples_*.jsonl` file.

    Returns:
        The question ID, or "" for tasks whose test split holds every question once.

    Raises:
        KeyError: If the task repeats questions but the record's document has no "id".
    """
    if task.copies == 1:
        return ""
    if "id" not in record["doc"]:
        raise KeyError(f"{task.name}: doc_id {record['doc_id']} has no 'id' field to check its {task.copies} copies on")
    return str(record["doc"]["id"])


def item_units(task: Task, leaves: np.ndarray, doc_ids: np.ndarray, doc_hashes: np.ndarray,
               question_ids: np.ndarray | None = None) -> ItemUnits:
    """Work out and check how a task's rows group into items.

    Args:
        task: The task.
        leaves: Leaf task of each row, rows sorted by (leaf, doc_id).
        doc_ids: lm-eval doc_id of each row.
        doc_hashes: lm-eval doc_hash of each row.
        question_ids: Dataset question ID of each row (`question_id`); required when
            `task.copies` > 1, ignored otherwise.

    Returns:
        The row-to-item mapping.

    Raises:
        ValueError: If a prompt-variant task's leaves do not hold the same documents in the same
            order, or a task with copies is not that many identical blocks of question IDs, either
            of which would make averaging pair the wrong rows.
    """
    n_rows = len(leaves)
    order = np.lexsort((doc_ids, leaves))
    if not np.array_equal(order, np.arange(n_rows)):
        raise ValueError(f"{task.name}: rows are not sorted by (leaf, doc_id)")
    names, counts = np.unique(leaves, return_counts=True)
    n_prompts = 1
    if task.prompt_variants:
        if len(names) < 2 or len(set(counts)) != 1:
            raise ValueError(f"{task.name}: expected several prompt variants of equal size, got {dict(zip(names, counts))}")
        shape = (len(names), counts[0])
        ids, hashes = doc_ids.reshape(shape), doc_hashes.reshape(shape)
        if not ((ids == ids[0]).all() and (hashes == hashes[0]).all()):
            raise ValueError(f"{task.name}: the prompt variants do not hold the same documents")
        n_prompts = len(names)
    if task.copies == 1:
        return ItemUnits(n_rows, n_prompts)
    if not task.prompt_variants and len(names) > 1:
        raise ValueError(f"{task.name}: copies are only supported for single tasks and prompt variants, "
                         f"not for a group of {len(names)} different subtasks")
    if question_ids is None or len(question_ids) != n_rows:
        raise ValueError(f"{task.name}: the test split holds every question {task.copies} times; "
                         f"one question ID per row is needed to check that")
    for name in names:
        in_leaf = leaves == name
        ids, questions = doc_ids[in_leaf], np.asarray(question_ids)[in_leaf]
        if len(ids) % task.copies or not np.array_equal(ids, np.arange(len(ids))):
            raise ValueError(f"{task.name} {name}: expected doc ids 0..n-1 with n divisible by {task.copies}")
        blocks = questions.reshape(task.copies, -1)
        if not (blocks == blocks[0]).all():
            raise ValueError(f"{task.name} {name}: the test split is not {task.copies} copies of the same "
                             f"questions in the same order")
        if len(np.unique(blocks[0])) != blocks.shape[1]:
            raise ValueError(f"{task.name} {name}: question IDs repeat within a copy")
    return ItemUnits(n_rows, n_prompts, task.copies)


# ---- Per-item cache --------------------------------------------------------------------------------

def item_cache_path(language_dir: Path, run: str, iteration: str) -> Path:
    """Cache file of one checkpoint's per-item correctness."""
    return language_dir / "item_cache" / run / f"{iteration}.npz"


def cache_is_current(path: Path, results_paths: dict[str, Path], tasks: tuple[Task, ...] | list[Task]) -> bool:
    """Whether a cache file was built from these results files with these tasks and measures.

    Args:
        path: Cache file.
        results_paths: Results JSON per setting.
        tasks: Tasks the cache must cover.

    Returns:
        True if the cache can be used as is.
    """
    if not path.exists():
        return False
    with np.load(path) as cached:
        if any(f"{setting}__results" not in cached or str(cached[f"{setting}__results"]) != p.name
               for setting, p in results_paths.items()):
            return False
        # Caches written before `Task.copies` existed have no copies entry: they hold every question once.
        return all(f"{task.name}__metric" in cached and str(cached[f"{task.name}__metric"]) == task.metric
                   and int(cached.get(f"{task.name}__copies", 1)) == task.copies
                   for task in tasks)


def build_item_cache(language_dir: Path, run: str, iteration: str, tasks: tuple[Task, ...] | list[Task]) -> Path:
    """Cache one checkpoint's per-item correctness (0/1) for every task, rows sorted by (leaf, doc_id).

    Reads the --log_samples files streamed line by line and checks item counts, 0/1 values and
    per-leaf means against lm-eval's reported scores. Settings are those the tasks use. An existing
    cache is reused when it was built from the same results files with the same measures.

    Args:
        language_dir: The language's evaluation folder, `Language.eval_dir(repo)`.
        run: Run name.
        iteration: Checkpoint folder.
        tasks: Tasks to cache.

    Returns:
        The cache path.
    """
    out = item_cache_path(language_dir, run, iteration)
    settings = sorted({task.setting for task in tasks})
    paths = {setting: results_path(language_dir, run, iteration, setting) for setting in settings}
    if cache_is_current(out, paths, tasks):
        return out
    arrays = {f"{setting}__results": np.array(p.name) for setting, p in paths.items()}
    loaded = {setting: load_checked_results(p, setting) for setting, p in paths.items()}
    for task in tasks:
        results, path = loaded[task.setting], paths[task.setting]
        stamp = results_stamp(path)
        rows = []
        for leaf in leaf_tasks(results, task.name):
            sample = path.parent / f"samples_{leaf}_{stamp}.jsonl"
            leaf_rows = []
            with sample.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    value = float(record[task.metric])
                    if value not in (0.0, 1.0):
                        raise ValueError(f"{sample}: {task.metric} = {value}")
                    leaf_rows.append((leaf, int(record["doc_id"]), record["doc_hash"], value,
                                      question_id(task, record)))
            if len(leaf_rows) != results["n-samples"][leaf]["effective"]:
                raise ValueError(f"{sample}: {len(leaf_rows)} items, results JSON says "
                                 f"{results['n-samples'][leaf]['effective']}")
            mean = np.mean([row[3] for row in leaf_rows])
            if not math.isclose(mean, results["results"][leaf][f"{task.metric},none"], abs_tol=1e-9):
                raise ValueError(f"{run} {iteration} {leaf}: per-item mean {mean} != reported score")
            rows += leaf_rows
        rows.sort(key=lambda row: (row[0], row[1]))
        arrays[f"{task.name}__keys"] = np.array([f"{row[0]}/{row[1]}" for row in rows])
        arrays[f"{task.name}__hash"] = np.array([row[2] for row in rows])
        arrays[f"{task.name}__correct"] = np.array([row[3] for row in rows], dtype=np.int8)
        arrays[f"{task.name}__metric"] = np.array(task.metric)
        arrays[f"{task.name}__copies"] = np.array(task.copies)
        if task.copies > 1:
            arrays[f"{task.name}__question"] = np.array([row[4] for row in rows])
            # Fails here, before the cache is written, if the copies do not line up.
            item_units(task, *split_keys(arrays[f"{task.name}__keys"]), arrays[f"{task.name}__hash"],
                       arrays[f"{task.name}__question"])
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f"{out.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.rename(out)
    return out


def split_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split cache keys "leaf/doc_id" into leaf names and integer doc ids."""
    parts = np.char.rpartition(keys.astype(str), "/")
    return parts[:, 0], parts[:, 2].astype(np.int64)


def cached_item_units(cached: Mapping[str, np.ndarray], task: Task) -> ItemUnits:
    """The row-to-item mapping of a task from an open item cache file (`np.load` of `build_item_cache`).

    Args:
        cached: The loaded cache.
        task: The task.

    Returns:
        The checked row-to-item mapping, as `item_units` gives it.
    """
    questions = cached[f"{task.name}__question"] if task.copies > 1 else None
    return item_units(task, *split_keys(cached[f"{task.name}__keys"]), cached[f"{task.name}__hash"], questions)


# ---- Statistics --------------------------------------------------------------------------------------

def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def sign_test_p(d: np.ndarray) -> float:
    """Two-sided exact sign test of per-item differences: items with d > 0 vs d < 0.

    For 0/1 scores (d in {-1, 0, 1}) this is the exact McNemar test.
    """
    # Imported here so that the module (e.g. build_item_cache) also loads where scipy is missing.
    from scipy.stats import binomtest
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0


def paired_bootstrap(diff: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap the mean of per-item differences.

    When every difference is -1, 0 or 1 (one 0/1 score per item), resampling n items with
    replacement only changes how many of each value are drawn, so the counts are drawn from a
    multinomial instead of materialising n_resamples x n indices. Otherwise (prompt-variant
    tasks) items are resampled directly.

    Args:
        diff: Per-item treatment minus reference score.
        n_resamples: Number of bootstrap resamples.
        rng: Random generator.

    Returns:
        The bootstrap distribution of the mean difference.
    """
    values = np.array([-1.0, 0.0, 1.0])
    counts = np.array([(diff == v).sum() for v in values])
    if counts.sum() == len(diff):
        draws = rng.multinomial(len(diff), counts / len(diff), size=n_resamples)
        return draws @ values / len(diff)
    return bootstrap_means(diff, n_resamples, rng)


def bootstrap_means(d: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap distribution of the mean of d over items (items resampled with replacement)."""
    return np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_resamples)])


def sign_flip_p(d: np.ndarray, n_flips: int, rng: np.random.Generator, chunk: int = 2_000) -> float:
    """Two-sided sign-flip permutation p-value of mean(d) = 0, with the +1 correction.

    Args:
        d: Per-item differences.
        n_flips: Number of random sign flips; the smallest possible p is 1 / (n_flips + 1).
        rng: Random generator.
        chunk: Flips drawn at once (changes the random stream, so keep it fixed).

    Returns:
        The p-value.
    """
    observed, hits = abs(d.mean()), 0
    for start in range(0, n_flips, chunk):
        signs = rng.integers(0, 2, size=(min(chunk, n_flips - start), len(d)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ d / len(d)) >= observed - 1e-12).sum())
    return (hits + 1) / (n_flips + 1)


def sign_flip_mean_p(ds: list[np.ndarray], n_flips: int, rng: np.random.Generator,
                     chunk: int = 1_000) -> tuple[float, np.ndarray]:
    """Sign-flip test of the mean over tasks of each task's mean difference.

    Every task's items are flipped independently; the statistic is the unweighted mean of the
    task means, so each task counts equally whatever its number of items.

    Args:
        ds: Per-item differences of each task (already scaled, e.g. by 1 / (1 - chance)).
        n_flips: Number of random sign flips.
        rng: Random generator.
        chunk: Flips drawn at once (changes the random stream, so keep it fixed).

    Returns:
        The two-sided p-value with the +1 correction, and the observed statistic's flipped
        distribution.
    """
    observed = np.mean([d.mean() for d in ds])
    flipped = np.zeros(n_flips)
    for d in ds:
        for start in range(0, n_flips, chunk):
            k = min(chunk, n_flips - start)
            signs = rng.integers(0, 2, size=(k, len(d)), dtype=np.int8) * 2 - 1
            flipped[start:start + k] += signs @ d / len(d)
    flipped /= len(ds)
    return ((np.abs(flipped) >= abs(observed) - 1e-12).sum() + 1) / (n_flips + 1), flipped
