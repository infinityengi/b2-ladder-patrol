"""Pure post-processing, profile loading and the lazy torch import of the OWLv2 adapter."""

import sys

import numpy as np
import pytest

from lp_perception import owlv2


def test_postprocess_threshold_nms_and_top_k():
    boxes = np.array(
        [
            [0.5, 0.5, 0.4, 0.4],  # kept
            [0.5, 0.5, 0.4, 0.4],  # duplicate of the first: suppressed by NMS
            [0.1, 0.1, 0.1, 0.1],  # separate, kept
            [0.9, 0.9, 0.1, 0.1],  # below threshold
        ]
    )
    scores = np.array([0.9, 0.8, 0.5, 0.2])
    out = owlv2.postprocess(scores, boxes, (100, 100), threshold=0.3, nms_iou=0.5, top_k=5)
    assert [d["confidence"] for d in out] == [0.9, 0.5]
    assert owlv2.postprocess(scores, boxes, (100, 100), threshold=0.3, nms_iou=0.5, top_k=1)[
        0
    ]["confidence"] == 0.9


def test_square_padding_scales_boxes_by_the_longer_side():
    # 50 rows x 100 cols: OWLv2 pads to 100x100, so normalised boxes scale by 100.
    boxes = np.array([[0.5, 0.25, 0.2, 0.4]])
    out = owlv2.postprocess(np.array([0.9]), boxes, (50, 100), threshold=0.3, nms_iou=0.5, top_k=1)
    assert out[0]["box_xyxy"] == [40.0, 5.0, 60.0, 45.0]
    assert out[0]["label"] == "ladder" and out[0]["learned"] is True


def test_degenerate_and_out_of_frame_boxes_are_clipped_or_dropped():
    boxes = np.array([[0.5, 0.5, 0.0, 0.2], [0.99, 0.5, 0.2, 0.2]])
    out = owlv2.postprocess(np.array([0.9, 0.8]), boxes, (100, 100), threshold=0.3,
                            nms_iou=0.5, top_k=5)
    assert len(out) == 1
    x0, y0, x1, y1 = out[0]["box_xyxy"]
    assert x1 == 100.0 and 0.0 <= x0 < x1 and y0 < y1


def test_profiles_are_loaded_from_config():
    rr = owlv2.load_profile("real-recording")
    assert (rr["threshold"], rr["nms_iou"], rr["top_k"], len(rr["queries"])) == (0.3, 0.5, 5, 7)
    syn = owlv2.load_profile("synthetic-scene")
    assert syn["threshold"] == 0.74 and syn["top_k"] == 1
    assert syn["queries"] == ["a ladder", "a stepladder"]
    assert owlv2.load_profile()["threshold"] == rr["threshold"]
    assert "reflection" not in rr


def test_missing_torch_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(owlv2.DetectorUnavailable, match="pip install"):
        owlv2.OWLv2Detector(device="cpu")


def test_default_model_is_pinned_and_local_copies_are_not():
    assert owlv2.model_revision(owlv2.DEFAULT_MODEL) == owlv2.DEFAULT_REVISION
    assert owlv2.model_revision("some/local-copy") is None
