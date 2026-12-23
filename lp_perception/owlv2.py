"""OWLv2 open-vocabulary ladder detector: pure post-processing and a lazy torch/transformers adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "detector.yaml"
DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"
DEFAULT_REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
LICENCE = "Apache-2.0"
LABEL = "ladder"
INSTALL_HINT = (
    "OWLv2 detection needs torch, transformers and Pillow; "
    "install with: pip install -e '.[detect]'"
)


class DetectorUnavailable(RuntimeError):
    """The detector cannot run in this environment."""


def model_revision(model: str | Path) -> str | None:
    """Pin the default model to the revision used for the recorded results."""
    return DEFAULT_REVISION if str(model) == DEFAULT_MODEL else None


def load_profile(name: str | None = None, path: str | Path | None = None) -> dict[str, Any]:
    data = yaml.safe_load(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    name = name or data["default_profile"]
    try:
        profile = data["profiles"][name]
    except KeyError as exc:
        raise DetectorUnavailable(f"unknown detector profile {name!r}") from exc
    return {"name": name, **profile}


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], others[:, 0])
    y0 = np.maximum(box[1], others[:, 1])
    x1 = np.minimum(box[2], others[:, 2])
    y1 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    others_area = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + others_area - inter, 1e-12)


def postprocess(
    scores: Any,
    boxes_cxcywh: Any,
    image_shape: tuple[int, ...],
    *,
    threshold: float,
    nms_iou: float,
    top_k: int,
) -> list[dict[str, Any]]:
    """Turn OWLv2 per-patch scores and normalised cxcywh boxes into pixel xyxy detections.

    OWLv2 pads each frame to a square of side max(H, W), so boxes scale by that side.
    """
    height, width = image_shape[:2]
    side = max(height, width)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    boxes = np.asarray(boxes_cxcywh, dtype=np.float64).reshape(-1, 4) * side
    xyxy = np.stack(
        [
            boxes[:, 0] - boxes[:, 2] / 2,
            boxes[:, 1] - boxes[:, 3] / 2,
            boxes[:, 0] + boxes[:, 2] / 2,
            boxes[:, 1] + boxes[:, 3] / 2,
        ],
        axis=1,
    )
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
    valid = (scores > threshold) & (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    candidates = np.flatnonzero(valid)
    candidates = candidates[np.argsort(-scores[candidates], kind="stable")]

    kept: list[int] = []
    for index in candidates:
        if not kept or _iou(xyxy[index], xyxy[kept]).max() <= nms_iou:
            kept.append(int(index))
        if len(kept) >= top_k:
            break
    return [
        {
            "box_xyxy": [float(v) for v in xyxy[index]],
            "confidence": float(scores[index]),
            "label": LABEL,
            "tags": [],
            "learned": True,
            "is_oracle": False,
        }
        for index in kept
    ]


class OWLv2Detector:
    """Open-vocabulary detector; all queries collapse into the single class "ladder"."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        profile_name: str | None = None,
        device: str = "cpu",
    ) -> None:
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:
            raise DetectorUnavailable(INSTALL_HINT) from exc
        self.profile = load_profile(profile_name)
        self.queries = tuple(str(q) for q in self.profile["queries"])
        self.threshold = float(self.profile["threshold"])
        self.nms_iou = float(self.profile["nms_iou"])
        self.top_k = int(self.profile["top_k"])
        self.device = device
        self.model_repo = str(model)
        self._torch = torch
        revision = model_revision(model)
        # The slow processor produced the published boxes; the fast one differs slightly.
        self._processor = Owlv2Processor.from_pretrained(
            model, revision=revision or "main", use_fast=False
        )
        self._model = Owlv2ForObjectDetection.from_pretrained(
            model, revision=revision or "main"
        ).to(device).eval()
        self.identity = {
            "backend": "owlv2",
            "threshold": self.threshold,
            "weights_sha256": None,
            "model_repo": self.model_repo,
            "revision": revision,
            "licence": LICENCE,
            "device": device,
            "queries": list(self.queries),
            "nms_iou": self.nms_iou,
            "top_k": self.top_k,
            "protocol": 1,
        }

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        K: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        del depth, K
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or (
            rgb.ndim != 3 or rgb.shape[2] != 3
        ):
            raise ValueError("rgb must be an HxWx3 uint8 numpy array")
        from PIL import Image

        inputs = self._processor(
            images=Image.fromarray(rgb),
            text=[list(self.queries)],
            return_tensors="pt",
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with self._torch.inference_mode():
            outputs = self._model(**inputs)
        scores = self._torch.sigmoid(outputs.logits[0]).max(dim=-1).values
        detections = postprocess(
            scores.float().cpu().numpy(),
            outputs.pred_boxes[0].float().cpu().numpy(),
            rgb.shape[:2],
            threshold=self.threshold,
            nms_iou=self.nms_iou,
            top_k=self.top_k,
        )
        meta = {
            "model_repo": self.model_repo,
            "threshold": self.threshold,
            "nms_iou": self.nms_iou,
            "top_k": self.top_k,
            "query": list(self.queries),
            "device": self.device,
            "profile": self.profile["name"],
        }
        for detection in detections:
            detection["backend"] = "owlv2"
            detection["meta"] = dict(meta)
        return detections
