"""One box per animal when SpeciesNet runs next to an object model.

Both find the same animals, so ``union`` returns two boxes for one: SpeciesNet's
``deer`` and, on the same spot, YOLO's ``dog``.  :func:`merge_animals` joins them.
"""

from __future__ import annotations

import dataclasses
import logging

from pyzm.models.config import DetectorConfig, ModelFramework
from pyzm.models.detection import BBox, Detection

logger = logging.getLogger("pyzm.ml")

#: The animals of the COCO models.  Anything else such a model finds, a person
#: above all, is never merged into an animal.
_COCO_ANIMALS = frozenset({
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
})
#: SpeciesNet's label for an animal it cannot name.
_UNNAMED = "animal"


def overlap(a: BBox, b: BBox) -> float:
    """Return the area two boxes share, as a part of the area they cover together."""
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a.area + b.area - shared)


def merge_animals(detections: list[Detection], config: DetectorConfig) -> list[Detection]:
    """Join the boxes that SpeciesNet and another model put on the same animal.

    SpeciesNet's box stays.  Its name does too, unless it is only ``animal`` or
    ``merge_keep`` lets the other model's label win over it.  Off unless
    ``merge_overlap`` is set.
    """
    if config.merge_overlap is None:
        return detections
    namers = {
        name
        for mc in config.models if mc.framework == ModelFramework.SPECIESNET
        for name in (mc.name, "SpeciesNet", mc.framework.value)
    }
    animals = [i for i, d in enumerate(detections) if d.model_name in namers]

    pairs = sorted(
        (
            (overlap(detections[i].bbox, other.bbox), i, j)
            for i in animals for j, other in enumerate(detections)
            if j not in animals and (other.label in _COCO_ANIMALS or other.label == detections[i].label)
        ),
        reverse=True,
    )
    merged = list(detections)
    dropped: set[int] = set()
    # A model has one box per animal, so its second box on this spot is a second animal.
    taken: set[tuple[int, str]] = set()
    given: dict[int, float] = {}  # how sure the other model was of a label it gave
    for share, i, j in pairs:
        animal, other = detections[i], detections[j]
        if share < config.merge_overlap or j in dropped or (i, other.model_name) in taken:
            continue
        dropped.add(j)
        taken.add((i, other.model_name))
        wins = animal.label == _UNNAMED or animal.label in config.merge_keep.get(other.label, [])
        if wins and other.confidence > given.get(i, 0.0):
            given[i] = other.confidence
            merged[i] = dataclasses.replace(other, bbox=animal.bbox)
        logger.debug(
            "merge: %s:%.0f%% and %s:%.0f%% overlap by %.0f%%, now %s",
            animal.label, animal.confidence * 100, other.label, other.confidence * 100,
            share * 100, merged[i].label,
        )
    return [d for j, d in enumerate(merged) if j not in dropped]
