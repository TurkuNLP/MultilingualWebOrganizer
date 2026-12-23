"""Make the release folders of the four final classifiers, with display label names.

Each release folder holds what a user of the model needs and nothing else: ``model.safetensors``,
``tokenizer.json`` and ``tokenizer_config.json`` as relative symlinks to the training checkpoint,
and a ``config.json`` that is the checkpoint's with the labels renamed for display
(``label_display.DISPLAY_NAMES``: "Bad example" -> "Incoherent"). The label order, the weights
and therefore every logit stay the same. The training checkpoints are not changed, so
``classify_hplt.py`` and the analysis scripts keep reading the stored names. The figures that the
model card shows (``CARD_FIGURES``) are linked into every folder too, because the same card is
the README of all four models and refers to them by relative path.

Output: ``<repo>/results/models/release/<name>/`` for every name in ``MODELS``; upload these
folders to Hugging Face (uploading reads the files behind the symlinks). A folder that already
exists is left alone if it matches what would be written. Links missing from it (files added to
the release since it was made) are added; anything else that differs is an error.

Usage::

    python scripts/model_training/make_release_models.py [--verify]

``--verify`` loads every release model and its training checkpoint with transformers and checks
that they give identical logits on a few test inputs and differ only in the renamed labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_analysis"))
from label_display import DISPLAY_NAMES  # noqa: E402

LOGGER = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = "checkpoint-428174"
MODELS = {   # release name (as on Hugging Face) -> run folder under results/models
    "HPLT-WebOrganizer-topic": "topic/hplt-finetune/mmbert-topic-1",
    "HPLT-WebOrganizer-format": "format/hplt-finetune/mmbert-format-1",
    "HPLT-WebOrganizer-topic-nourl": "topic/hplt-finetune-nourl/mmbert-topic-nourl-1",
    "HPLT-WebOrganizer-format-nourl": "format/hplt-finetune-nourl/mmbert-format-nourl-1",
}
LINKED_FILES = ("model.safetensors", "tokenizer.json", "tokenizer_config.json")
CARD_FIGURES = {   # file name in the release folder -> figure in the repo (made by notebooks/classifier_final.ipynb)
    "accuracy_by_language.png": "results/figures/paper_accuracy_by_language.png",
}
VERIFY_INPUTS = (
    "https://www.example.it/pagina-non-trovata\n\nPagina non trovata.",
    "https://example.org/recipes/bread\n\nMix the flour, water, salt and yeast, knead for ten minutes "
    "and let the dough rise for two hours.",
    "https://example.de/politik\n\nDer Bundestag hat am Donnerstag ein neues Gesetz beschlossen.",
)


def release_config(config: dict) -> dict:
    """The checkpoint's config with its labels renamed for display.

    Args:
        config: The checkpoint's parsed config.json.

    Returns:
        A copy with id2label and label2id renamed; label2id sorted by name as transformers writes it.

    Raises:
        ValueError: If the labels are not numbered 0..N-1, label2id disagrees with id2label, a
            renamed label is missing or a display name is already taken.
    """
    id2label = config["id2label"]
    if list(id2label) != [str(i) for i in range(len(id2label))]:
        raise ValueError(f"id2label keys {list(id2label)} are not 0..{len(id2label) - 1} in order")
    if config["label2id"] != {name: int(i) for i, name in id2label.items()}:
        raise ValueError("label2id does not invert id2label")
    names = list(id2label.values())
    for stored, shown in DISPLAY_NAMES.items():
        if names.count(stored) != 1:
            raise ValueError(f"{stored!r} appears {names.count(stored)} times in id2label, expected once")
        if shown in names:
            raise ValueError(f"The display name {shown!r} is already a label")
    renamed = [DISPLAY_NAMES.get(name, name) for name in names]
    if len(set(renamed)) != len(renamed):
        raise ValueError(f"Renamed labels are not unique: {renamed}")
    out = dict(config)
    out["id2label"] = {str(i): name for i, name in enumerate(renamed)}
    out["label2id"] = {name: i for name, i in sorted((name, i) for i, name in enumerate(renamed))}
    if out["label2id"] != {name: int(i) for i, name in out["id2label"].items()}:
        raise ValueError("The renamed label2id does not invert the renamed id2label")
    return out


def make_release(name: str, run: str) -> Path:
    """Write one release folder, or check that the existing one matches.

    Args:
        name: Release name, the folder name under results/models/release.
        run: Run folder of the trained model, relative to results/models.

    Returns:
        The release folder.

    Raises:
        FileNotFoundError: If a checkpoint file or a card figure is missing.
        FileExistsError: If the release folder exists and differs from what would be written in
            anything but missing links.
    """
    source = REPO / "results" / "models" / run / CHECKPOINT
    target = REPO / "results" / "models" / "release" / name
    sources = {file_name: source / file_name for file_name in LINKED_FILES}
    sources |= {file_name: REPO / path for file_name, path in CARD_FIGURES.items()}
    for path in (source / "config.json", *sources.values()):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing")
    config_text = json.dumps(release_config(json.loads((source / "config.json").read_text(encoding="utf-8"))),
                             indent=2, ensure_ascii=False) + "\n"
    links = {file_name: path.relative_to(target, walk_up=True) for file_name, path in sources.items()}

    if target.exists():
        expected = {"config.json", *links}
        present = {path.name for path in target.iterdir()}
        same = (present <= expected and "config.json" in present
                and (target / "config.json").read_text(encoding="utf-8") == config_text
                and all((target / f).is_symlink() and (target / f).readlink() == link
                        for f, link in links.items() if f in present))
        if not same:
            raise FileExistsError(f"{target} exists and differs from what would be written; remove it to remake it")
        missing = sorted(expected - present)
        for file_name in missing:
            (target / file_name).symlink_to(links[file_name])
        if missing:
            LOGGER.info("%s: linked the missing %s", target, ", ".join(missing))
        else:
            LOGGER.info("%s is up to date", target)
        return target

    target.mkdir(parents=True)
    for file_name, link in links.items():
        (target / file_name).symlink_to(link)
    (target / "config.json").write_text(config_text, encoding="utf-8")
    LOGGER.info("%s: written (config renamed: %s; %s linked to %s; card figures %s linked)", target,
                ", ".join(f"{a} -> {b}" for a, b in DISPLAY_NAMES.items()), ", ".join(LINKED_FILES), source,
                ", ".join(CARD_FIGURES))
    return target


def verify(name: str, run: str) -> None:
    """Check that a release model and its checkpoint differ only in the renamed labels.

    Args:
        name: Release name.
        run: Run folder of the trained model, relative to results/models.

    Raises:
        ValueError: If the configs differ in anything but the labels, or the logits differ.
    """
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    source = REPO / "results" / "models" / run / CHECKPOINT
    target = REPO / "results" / "models" / "release" / name
    old, new = AutoConfig.from_pretrained(source), AutoConfig.from_pretrained(target)
    expected = [DISPLAY_NAMES.get(old.id2label[i], old.id2label[i]) for i in range(old.num_labels)]
    if [new.id2label[i] for i in range(new.num_labels)] != expected:
        raise ValueError(f"{name}: id2label is not the checkpoint's renamed")
    differing = {key for key in old.to_dict().keys() | new.to_dict().keys()
                 if old.to_dict().get(key) != new.to_dict().get(key)} - {"id2label", "label2id", "_name_or_path"}
    if differing:
        raise ValueError(f"{name}: config differs from the checkpoint's in {sorted(differing)}")
    tokenizer = AutoTokenizer.from_pretrained(target)
    batch = tokenizer(list(VERIFY_INPUTS), padding=True, return_tensors="pt")
    logits = []
    for path in (source, target):
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
        with torch.no_grad():
            logits.append(model(**batch).logits)
        del model
    if not torch.equal(logits[0], logits[1]):
        raise ValueError(f"{name}: logits differ from the checkpoint's")
    top = [new.id2label[int(i)] for i in logits[1].argmax(dim=1)]
    LOGGER.info("%s: identical logits on %d inputs; top labels %s", name, len(VERIFY_INPUTS), top)


def main() -> None:
    """Write or check every release folder, and optionally verify the models."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="Load the models and compare their logits")
    parser.add_argument("--only", choices=sorted(MODELS), nargs="+", help="Release names to make (default: all)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for name in args.only or MODELS:
        make_release(name, MODELS[name])
        if args.verify:
            verify(name, MODELS[name])


if __name__ == "__main__":
    main()
