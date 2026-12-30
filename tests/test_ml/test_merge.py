"""Tests for joining the boxes SpeciesNet and an object model put on one animal."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pyzm.ml.detector import Detector
from pyzm.ml.merge import merge_animals, overlap
from pyzm.models.config import DetectorConfig, FrameStrategy, MatchStrategy, ModelConfig, ModelFramework
from pyzm.models.detection import BBox, Detection

SPOT = (100, 100, 200, 200)
NEAR = (105, 100, 205, 200)  # shares 90% with SPOT
APART = (180, 100, 280, 200)  # shares 11% with SPOT


def _sn(label, box=SPOT, conf=0.9):
    return Detection(label=label, confidence=conf, bbox=BBox(*box), model_name="Wildlife")


def _yolo(label, box=NEAR, conf=0.7, model="YOLO"):
    return Detection(label=label, confidence=conf, bbox=BBox(*box), model_name=model)


def _config(**kwargs):
    kwargs.setdefault("merge_overlap", 0.5)
    return DetectorConfig(
        models=[
            ModelConfig(name="Wildlife", framework=ModelFramework.SPECIESNET),
            ModelConfig(name="YOLO"),
        ],
        match_strategy=MatchStrategy.UNION, **kwargs,
    )


def _merged(detections, **kwargs):
    return [(d.label, tuple(d.bbox.as_list())) for d in merge_animals(detections, _config(**kwargs))]


def test_overlap():
    assert overlap(BBox(0, 0, 10, 10), BBox(0, 0, 10, 10)) == 1
    assert overlap(BBox(0, 0, 10, 10), BBox(0, 0, 10, 5)) == 0.5
    assert overlap(BBox(0, 0, 10, 10), BBox(10, 0, 20, 10)) == 0
    assert overlap(BBox(0, 0, 10, 10), BBox(30, 30, 40, 40)) == 0


def test_the_species_name_and_its_box_stay():
    assert _merged([_sn("coyote"), _yolo("dog")]) == [("coyote", SPOT)]


def test_the_order_of_the_models_does_not_matter():
    assert _merged([_yolo("dog"), _sn("coyote")]) == [("coyote", SPOT)]


def test_an_unnamed_animal_gets_the_other_name_and_confidence():
    (result,) = merge_animals([_sn("animal"), _yolo("cat", conf=0.6)], _config())
    assert (result.label, result.confidence, result.bbox) == ("cat", 0.6, BBox(*SPOT))


def test_an_unnamed_animal_gets_the_surest_of_two_names():
    found = [
        _sn("animal"), _yolo("cat", conf=0.4), _yolo("dog", conf=0.8, model="B"), _yolo("bear", conf=0.5, model="C"),
    ]
    assert _merged(found) == [("dog", SPOT)]


@pytest.mark.parametrize("label", ["person", "car", "truck", "suitcase"])
def test_other_objects_are_never_merged(label):
    assert _merged([_sn("animal"), _yolo(label, SPOT)]) == [("animal", SPOT), (label, SPOT)]


def test_a_label_both_models_give_is_merged():
    assert _merged([_sn("deer"), _yolo("deer")]) == [("deer", SPOT)]


def test_animals_side_by_side_stay_apart():
    assert _merged([_sn("deer"), _yolo("dog", APART)]) == [("deer", SPOT), ("dog", APART)]


def test_boxes_of_the_same_model_are_not_merged():
    assert len(_merged([_sn("deer"), _sn("deer", NEAR)])) == 2
    assert len(_merged([_yolo("dog"), _yolo("cat")])) == 2


def test_a_box_is_merged_into_the_closest_animal():
    left, right = (100, 100, 200, 200), (140, 100, 240, 200)
    found = [_sn("animal", left), _sn("animal", right), _yolo("cat", (135, 100, 235, 200))]
    assert _merged(found, merge_overlap=0.3) == [("animal", left), ("cat", right)]


def test_two_animals_under_one_box_both_stay():
    left, right = (100, 100, 210, 200), (195, 100, 300, 200)
    found = [_sn("cow", (100, 100, 300, 200)), _yolo("cow", left), _yolo("cow", right)]
    assert _merged(found) == [("cow", (100, 100, 300, 200)), ("cow", right)]


def test_other_objects_stay_when_there_is_no_animal():
    assert _merged([_yolo("person"), _yolo("dog", APART)]) == [("person", NEAR), ("dog", APART)]


def test_merge_keep_lets_the_dog_win_over_the_names_listed():
    keep = {"dog": ["coyote", "wolf"]}
    assert _merged([_sn("coyote"), _yolo("dog")], merge_keep=keep) == [("dog", SPOT)]
    assert _merged([_sn("fox"), _yolo("dog")], merge_keep=keep) == [("fox", SPOT)]
    assert _merged([_sn("coyote"), _yolo("cat")], merge_keep=keep) == [("coyote", SPOT)]


def test_off_by_default():
    assert DetectorConfig().merge_overlap is None
    assert len(_merged([_sn("coyote"), _yolo("dog")], merge_overlap=None)) == 2


@pytest.mark.parametrize("name", ["SpeciesNet", "speciesnet"])
def test_a_speciesnet_model_without_a_name(name):
    """Its backend calls itself SpeciesNet, the gateway client speciesnet."""
    config = DetectorConfig(models=[ModelConfig(framework=ModelFramework.SPECIESNET)], merge_overlap=0.5)
    deer = Detection(label="deer", confidence=0.9, bbox=BBox(*SPOT), model_name=name)
    assert merge_animals([deer, _yolo("dog")], config) == [deer]


def test_nothing_to_merge_without_speciesnet():
    config = DetectorConfig(models=[ModelConfig(name="YOLO")], merge_overlap=0.5)
    assert len(merge_animals([_yolo("dog"), _yolo("cat", SPOT)], config)) == 2


def test_the_merge_is_logged(caplog):
    with caplog.at_level(logging.DEBUG, logger="pyzm.ml"):
        _merged([_sn("coyote"), _yolo("dog")])
    assert "coyote:90% and dog:70% overlap by 90%, now coyote" in caplog.text


@pytest.mark.parametrize(
    ("value", "share"),
    [(0.5, 0.5), ("0.5", 0.5), ("50%", 0.5), (1, 1), (None, None), ("no", None), (False, None), (0, None)],
)
def test_merge_overlap_values(value, share, caplog):
    config = DetectorConfig.from_dict({"object": {"general": {"merge_overlap": value}}})
    assert config.merge_overlap == share
    assert not caplog.records


@pytest.mark.parametrize("value", ["half", 50, -1, True, "nan"])
def test_a_wrong_merge_overlap_is_reported_and_off(value, caplog):
    config = DetectorConfig.from_dict({"object": {"general": {"merge_overlap": value}}})
    assert config.merge_overlap is None
    assert "merge_overlap" in caplog.text


def test_merge_keep_from_the_object_section():
    section = {"general": {"merge_overlap": 0.6, "merge_keep": {"dog": ["wolf"], "cat": "bobcat"}}}
    config = DetectorConfig.from_dict({"object": section})
    assert (config.merge_overlap, config.merge_keep) == (0.6, {"dog": ["wolf"], "cat": ["bobcat"]})


def test_merge_keep_alone_is_reported(caplog):
    DetectorConfig.from_dict({"object": {"general": {"merge_keep": {"dog": ["wolf"]}}}})
    assert "does nothing without merge_overlap" in caplog.text


@pytest.mark.parametrize("key", ["merge_overlap", "merge_keep"])
def test_a_setting_in_the_wrong_section_is_reported(key, caplog):
    assert DetectorConfig.from_dict({"general": {key: 0.5}}).merge_overlap is None
    assert f"general.{key} has no effect" in caplog.text


def test_an_empty_object_section_that_is_not_used():
    config = DetectorConfig.from_dict({"general": {"model_sequence": "face"}, "object": None})
    assert config.merge_overlap is None


@pytest.mark.parametrize("value", [0, -1, 50])
def test_a_wrong_merge_overlap_in_python_is_refused(value):
    with pytest.raises(ValueError, match="merge_overlap"):
        DetectorConfig(merge_overlap=value)


def test_a_wrong_merge_keep_is_reported_and_ignored(caplog):
    config = DetectorConfig.from_dict({"object": {"general": {"merge_keep": ["dog"]}}})
    assert config.merge_keep == {}
    assert "merge_keep" in caplog.text


# -- through the Detector ------------------------------------------------------

def _detector(speciesnet, yolo, **kwargs):
    """A detector whose two models answer with the given results, one per frame."""
    from pyzm.ml.pipeline import ModelPipeline

    config = _config(**kwargs)
    detector = Detector(config=config)
    pipeline = ModelPipeline(config)
    for mc, answers in zip(config.models, (speciesnet, yolo)):
        backend = MagicMock(needs_exclusive_lock=False)
        backend.name = mc.name
        backend.detect.side_effect = answers
        pipeline._backends.append((mc, backend))
    pipeline._loaded = True
    detector._pipeline = pipeline
    return detector


IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)


def test_detect_merges_a_single_image():
    result = _detector([[_sn("coyote")]], [[_yolo("dog")]]).detect(IMAGE)
    assert result.labels == ["coyote"]


def test_detect_merges_an_image_file(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "a.png")
    cv2.imwrite(path, IMAGE)
    assert _detector([[_sn("coyote")]], [[_yolo("dog")]]).detect(path).labels == ["coyote"]


def test_a_name_the_pattern_drops_leaves_the_other_box():
    detector = _detector([[_sn("coyote")]], [[_yolo("dog")]], pattern="^dog$")
    assert detector.detect(IMAGE).labels == ["dog"]


def test_most_models_still_prefers_the_frame_both_models_agree_on():
    detector = _detector([[_sn("deer", conf=0.95)], [_sn("deer", conf=0.6)]], [[], [_yolo("dog", conf=0.3)]])
    result = detector.detect([("one", IMAGE), ("both", IMAGE)])
    assert (result.frame_id, result.labels) == ("both", ["deer"])


def test_the_first_strategy_merges_too():
    detector = _detector([[_sn("deer")]], [[_yolo("dog")]], frame_strategy=FrameStrategy.FIRST)
    assert detector.detect([("one", IMAGE), ("two", IMAGE)]).labels == ["deer"]


def test_url_mode_merges_what_the_gateway_found():
    """The way the hook calls ``pyzm.serve``: the gateway fetches the frame itself."""
    from pyzm.models.config import StreamConfig

    found = {"Wildlife": ("coyote", SPOT), "YOLO": ("dog", NEAR)}

    def post(url, data=None, **_):
        label, box = found[data["name"]]
        detection = {
            "label": label, "confidence": 0.9, "box": list(box), "type": "object",
            "model_name": data["name"],
        }
        response = MagicMock(status_code=200)
        response.json.return_value = {"detections": [detection]}
        return response

    detector = Detector(config=_config(), gateway="http://gpu:5000", gateway_mode="url")
    zm = MagicMock()
    zm.monitor.return_value = MagicMock(width=640, height=480)
    with patch("requests.post", side_effect=post):
        result = detector.detect_event(zm, 1, stream_config=StreamConfig(frame_set=["snapshot"]))
    assert result.labels == ["coyote"]
