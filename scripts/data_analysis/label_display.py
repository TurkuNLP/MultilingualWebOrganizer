"""Display names of labels: what readers see where the stored label name would mislead.

The labeller's prompt called one of the two extra categories "Bad example", and that stored name
stays everywhere data is kept: the prompts, the annotations, the fine-tuning datasets, the
classifiers' training checkpoints, the HPLT classification outputs and the mixture reports. Readers
see "Incoherent" instead (user decision 2026-12-17): in the paper's tables and figures, the model
and dataset cards, and the config.json of the released classifiers
(``results/models/release/``, written by ``scripts/model_training/make_release_models.py``).
Most pages with this label are too short to label rather than incoherent, so the paper explains
the name once.

Import it from scripts in this folder directly; from other folders and notebooks, add this folder
to ``sys.path`` first.
"""

from __future__ import annotations

DISPLAY_NAMES: dict[str, str] = {"Bad example": "Incoherent"}


def display_label(name: str) -> str:
    """The name to show for a stored label name.

    Args:
        name: Label name as stored (e.g. in a classifier's id2label or a mixture report).

    Returns:
        Its display name, or the name itself if it is not renamed.
    """
    return DISPLAY_NAMES.get(name, name)
