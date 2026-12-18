"""Copy the few-shot tasks whose evaluated item can appear among its own few-shot examples, with that fixed.

These tasks draw their few-shot examples from the split they evaluate but do not set
`fewshot_split`. Our lm-eval leaves the evaluated item out of its own examples only when
`fewshot_split` equals `test_split` (lm_eval/api/task.py, `fewshot_context`), so an item could
see itself, with its answer, among its examples (checked 2026-12-17: e.g. 10 of 103 Global PIQA
items per language, 17 of 550 Hungarian INCLUDE items). The copies written here are the same
configs with `fewshot_split` set to the evaluated split, under new names ending in `_noleak`:

    INCLUDE (letter answers)     include_base_44_<language>_noleak     from lm_eval/tasks/include/default/<Language>/
    Global PIQA, parallel cloze  global_piqa_parallel_cloze_<code>_noleak  from lm_eval/tasks/global_piqa/parallel_cloze/
    FIN-bench v2 GoldenSwag, ARC group_goldenswag_multi_cf_fbv2_noleak,  from lm_eval_tasks/finbench_v2/{goldenswag,arc_c}/cf/
                                 group_arc_challenge_fi_multi_cf_fbv2_noleak

The copies differ from the originals only in task, group and template names, the added
`fewshot_split`, and (FIN-bench) the dropped `tag:` lists, so that the copies do not join the
originals' tags. The script checks that, after resolving `include:`, each copy's config equals
the original's apart from these. Setting `fewshot_split` also changes which examples every other
item draws (lm-eval then samples one extra example to make room for removing the item), so the
copies must be rerun on every checkpoint, not only for the affected items.

Usage, from the repository root:
    python scripts/model_evaluation/generate_noleak_tasks.py
    python scripts/model_evaluation/generate_noleak_tasks.py --overwrite   # regenerate
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

LOGGER = logging.getLogger(__name__)

DEFAULT_LM_EVAL_TASKS = Path("environments/roihu/lm-evaluation-harness/lm_eval/tasks")
DEFAULT_OWN_TASKS = Path("scripts/model_evaluation/lm_eval_tasks")
DEFAULT_OUTPUT_DIR = Path("scripts/model_evaluation/lm_eval_tasks/noleak")
SUFFIX = "_noleak"

INCLUDE_LANGUAGES = ("German", "Spanish", "Hungarian", "Finnish", "Basque")
GLOBAL_PIQA_CODES = ("deu_latn", "spa_latn_spai", "hun_latn", "fin_latn", "eus_latn")


@dataclass(frozen=True)
class Source:
    """One folder of configs to copy.

    Attributes:
        folder: Folder of the original configs.
        output: Subfolder of the output folder for the copies.
        files: Config file names to copy (templates and task/group YAMLs).
        helpers: Python files the configs reference with `!function`, copied unchanged.
        templates: Template file names (included by the task YAMLs), which get `fewshot_split`.
    """

    folder: Path
    output: str
    files: tuple[str, ...]
    helpers: tuple[str, ...]
    templates: tuple[str, ...]


class FunctionLoader(yaml.SafeLoader):
    """YAML loader that keeps `!function` tags as ("!function", name) tuples."""


FunctionLoader.add_constructor("!function", lambda loader, node: ("!function", loader.construct_scalar(node)))


def resolve(path: Path) -> dict:
    """Load a task config with its `include:` chain merged in (the including file wins)."""
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=FunctionLoader)
    if "include" in config:
        base = resolve(path.parent / config.pop("include"))
        base.update(config)
        config = base
    return config


def template_name(name: str) -> str:
    """The copy's file name of a template ("_german_template_yaml" -> "_german_template_noleak_yaml")."""
    if not name.endswith("_yaml") and name != "_template":
        raise ValueError(f"Unexpected template name {name!r}")
    return f"{name.removesuffix('_yaml')}{SUFFIX}_yaml" if name.endswith("_yaml") else f"{name}{SUFFIX}_yaml"


def drop_tags(text: str) -> str:
    """Remove a top-level `tag:` block (the key and its indented or dashed list)."""
    lines, out, skipping = text.splitlines(keepends=True), [], False
    for line in lines:
        if line.startswith("tag:"):
            skipping = True
            continue
        if skipping and (line.startswith((" ", "-")) or not line.strip()):
            continue
        skipping = False
        out.append(line)
    return "".join(out)


def transform(text: str, names: set[str], templates: set[str], is_template: bool, source: Path) -> str:
    """Rename tasks, groups and templates, add `fewshot_split` to templates and drop tags.

    Raises:
        ValueError: If a template has no `test_split` or already sets `fewshot_split`, or a
            `task:`/`group:`/`include:` value is not one of the copied names.
    """
    text = drop_tags(text)
    out = []
    for line in text.splitlines(keepends=True):
        match = re.fullmatch(r"(task|group): (\S+)\n?", line)
        if match:
            if match.group(2) not in names:
                raise ValueError(f"{source}: {match.group(1)} {match.group(2)!r} is not a copied task")
            line = f"{match.group(1)}: {match.group(2)}{SUFFIX}\n"
        match = re.fullmatch(r"(\s*)- (\S+)\n?", line)
        if match and match.group(2) in names:
            line = f"{match.group(1)}- {match.group(2)}{SUFFIX}\n"
        match = re.fullmatch(r"include: (\S+)\n?", line)
        if match:
            if match.group(1) not in templates:
                raise ValueError(f"{source}: includes {match.group(1)!r}, which is not a copied template")
            line = f"include: {template_name(match.group(1))}\n"
        out.append(line)
    text = "".join(out)
    if is_template:
        if "fewshot_split" in text:
            raise ValueError(f"{source} already sets fewshot_split")
        match = re.search(r"^test_split: (\S+)\n", text, flags=re.MULTILINE)
        if match is None:
            raise ValueError(f"{source} has no test_split")
        text = (text[:match.end()] + "# Set so that lm-eval leaves the evaluated item out of its own few-shot examples.\n"
                + f"fewshot_split: {match.group(1)}\n" + text[match.end():])
    return f"# Copied from {source} by scripts/model_evaluation/generate_noleak_tasks.py; do not edit.\n" + text


def sources(lm_eval_tasks: Path, own_tasks: Path) -> list[Source]:
    """The folders to copy and their files."""
    found = []
    for language in INCLUDE_LANGUAGES:
        folder = lm_eval_tasks / "include" / "default" / language
        found.append(Source(folder, f"include/{language}",
                            tuple(sorted(p.name for p in folder.glob("*.yaml"))) + (f"_{language.lower()}_template_yaml",),
                            ("utils.py",), (f"_{language.lower()}_template_yaml",)))
    folder = lm_eval_tasks / "global_piqa" / "parallel_cloze"
    found.append(Source(folder, "global_piqa", tuple(f"{code}.yaml" for code in GLOBAL_PIQA_CODES) + ("_template",),
                        (), ("_template",)))
    for name in ("goldenswag", "arc_c"):
        folder = own_tasks / "finbench_v2" / name / "cf"
        templates = tuple(sorted(p.name for p in folder.iterdir() if p.name.startswith("_") and p.name.endswith("_yaml")))
        helpers = tuple(sorted(p.name for p in folder.glob("*.py")))
        found.append(Source(folder, f"finbench_v2_{name}", tuple(sorted(p.name for p in folder.glob("*.yaml"))) + templates,
                            helpers, templates))
    return found


def task_names(source: Source) -> set[str]:
    """Task and group names defined in a source folder."""
    names = set()
    for name in source.files:
        if name in source.templates:
            continue
        config = yaml.load((source.folder / name).read_text(encoding="utf-8"), Loader=FunctionLoader)
        for key in ("task", "group"):
            if isinstance(config.get(key), str):
                names.add(config[key])
    return names


def check_copy(source: Source, target: Path, names: set[str]) -> None:
    """Check that each copied task config equals the original apart from names, fewshot_split and tags.

    Raises:
        ValueError: If a copy differs in anything else.
    """
    for name in source.files:
        if name in source.templates:
            continue
        original, copy = resolve(source.folder / name), resolve(target / name)
        expected = {key: value for key, value in original.items() if key != "tag"}
        for key in ("task", "group"):
            if isinstance(expected.get(key), str):
                expected[key] = f"{expected[key]}{SUFFIX}"
        if isinstance(expected.get("task"), list):
            expected["task"] = [f"{t}{SUFFIX}" if t in names else t for t in expected["task"]]
        if "group" not in original:
            expected["fewshot_split"] = original["test_split"]
        if copy != expected:
            differing = sorted(k for k in set(copy) | set(expected) if copy.get(k) != expected.get(k))
            raise ValueError(f"{target / name} differs from {source.folder / name} in {differing}")


def write_source(source: Source, output_dir: Path, overwrite: bool) -> None:
    """Write the copies of one source folder and check them."""
    names = task_names(source)
    target = output_dir / source.output
    files = {}
    for name in source.files:
        out_name = template_name(name) if name in source.templates else name
        files[out_name] = transform((source.folder / name).read_text(encoding="utf-8"), names,
                                    set(source.templates), name in source.templates, source.folder / name)
    target.mkdir(parents=True, exist_ok=True)
    expected = set(files) | set(source.helpers)
    unexpected = sorted(p.name for p in target.iterdir() if p.name not in expected and p.name != "__pycache__")
    if unexpected:
        raise FileExistsError(f"{target} holds files this script does not write: {unexpected}")
    changed = [n for n, text in files.items() if (target / n).exists() and (target / n).read_text(encoding="utf-8") != text]
    changed += [h for h in source.helpers if (target / h).exists()
                and (target / h).read_bytes() != (source.folder / h).read_bytes()]
    if changed and not overwrite:
        raise FileExistsError(f"{len(changed)} files in {target} would change (e.g. {changed[:3]}); pass --overwrite")
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    for helper in source.helpers:
        shutil.copyfile(source.folder / helper, target / helper)
    check_copy(source, target, names)
    LOGGER.info("%s: %d files (%d changed), tasks %s", target, len(files) + len(source.helpers), len(changed),
                ", ".join(sorted(f"{n}{SUFFIX}" for n in names)))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lm-eval-tasks", type=Path, default=DEFAULT_LM_EVAL_TASKS,
                        help="lm_eval/tasks folder of the lm-eval checkout (default: %(default)s)")
    parser.add_argument("--own-tasks", type=Path, default=DEFAULT_OWN_TASKS,
                        help="Our extra task folder holding finbench_v2/ (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Folder for the copies (default: %(default)s)")
    parser.add_argument("--overwrite", action="store_true", help="Replace copies whose content changes")
    return parser.parse_args()


def main() -> None:
    """Write and check the copies."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    for source in sources(args.lm_eval_tasks, args.own_tasks):
        write_source(source, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
