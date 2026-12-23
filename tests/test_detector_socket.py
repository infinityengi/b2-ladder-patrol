"""RemoteDetector against the real Unix-socket server, with a fake detector."""

import threading
from contextlib import contextmanager

import numpy as np
import pytest

from lp_perception import detector_socket as ds
from lp_perception.owlv2 import DetectorUnavailable

IDENTITY = {
    "backend": "fake",
    "threshold": 0.3,
    "weights_sha256": None,
    "model_repo": "fake/model",
    "revision": None,
    "licence": "Apache-2.0",
    "device": "cpu",
    "queries": ["a ladder"],
    "nms_iou": 0.5,
    "top_k": 1,
}


@contextmanager
def _server(detector):
    stop = threading.Event()
    thread = threading.Thread(
        target=ds.serve, args=("s.sock", detector, IDENTITY, stop), daemon=True
    )
    thread.start()
    try:
        yield ds.RemoteDetector("s.sock", ready_timeout=5, request_timeout=5)
    finally:
        stop.set()
        thread.join(5)


def test_round_trip_sends_rgb_and_k_and_annotates_detections(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake(rgb, depth, K):
        calls.append((rgb.shape, K.tolist(), depth))
        return [{"box_xyxy": [1.0, 2.0, 3.0, 4.0], "confidence": 0.7, "tags": [], "label": "ladder"}]

    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    with _server(fake) as remote:
        out = remote.detect(rgb, None, np.eye(3))
    assert calls == [((4, 6, 3), np.eye(3).tolist(), None)]
    assert np.array_equal(rgb, np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3))
    assert out[0]["confidence"] == 0.7 and out[0]["box_xyxy"] == [1.0, 2.0, 3.0, 4.0]
    assert out[0]["backend"] == "fake (remote)"
    assert out[0]["meta"]["threshold"] == 0.3 and out[0]["meta"]["top_k"] == 1


def test_server_side_errors_reach_the_client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def broken(rgb, depth, K):
        raise RuntimeError("boom")

    with _server(broken) as remote:
        with pytest.raises(DetectorUnavailable, match="boom"):
            remote.detect(np.zeros((2, 2, 3), np.uint8), None, np.eye(3))


def test_serve_refuses_to_replace_a_regular_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("keep")
    with pytest.raises(DetectorUnavailable, match="not a socket"):
        ds.serve(path, None, {}, threading.Event())
    assert path.read_text() == "keep"
