"""Ladder pin scoring against M2 ground-truth exports."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PinScore:
    recall: float | None
    pin_error_m: float | None
    pin_error_max_m: float | None
    matched: int
    gt_count: int
    prediction_count: int
    unmatched_predictions: int
    reid_consistent: bool | None = None
    revisit_counts: dict[str, int] | None = None
    gt_tag_sets: dict[str, list[str]] | None = None

    @property
    def recall_gate(self) -> bool:
        return self.recall is not None and self.recall >= 0.95

    @property
    def pin_error_gate(self) -> bool:
        return self.pin_error_m is not None and self.pin_error_m < 0.3

    @property
    def reid_gate(self) -> bool:
        return self.reid_consistent is True

    def as_dict(self) -> dict[str, Any]:
        return {
            "recall": self.recall,
            "pin_error_m": self.pin_error_m,
            "pin_error_max_m": self.pin_error_max_m,
            "matched": self.matched,
            "gt_count": self.gt_count,
            "prediction_count": self.prediction_count,
            "unmatched_predictions": self.unmatched_predictions,
            "recall_gate": self.recall_gate,
            "pin_error_gate": self.pin_error_gate,
            "reid_consistent": self.reid_consistent,
            "revisit_counts": self.revisit_counts or {},
            "gt_tag_sets": self.gt_tag_sets or {},
            "reid_gate": self.reid_gate,
        }


def _prediction_fields(prediction: Any) -> tuple[str | None, float, float]:
    if isinstance(prediction, dict):
        ladder_type = prediction.get("type", prediction.get("ladder_type"))
        pose = prediction["pose"]
        if isinstance(pose, dict):
            return ladder_type, float(pose["x"]), float(pose["y"])
        return ladder_type, float(pose[0]), float(pose[1])
    pose = prediction.pose
    ladder_type = getattr(prediction, "ladder_type", None)
    return ladder_type, float(pose[0]), float(pose[1])


def _tag(prediction: Any) -> str | None:
    tag = prediction.get("tag") if isinstance(prediction, dict) else getattr(prediction, "tag", None)
    if not isinstance(tag, str) or not tag.strip():
        return None
    return tag.strip()


def _viewpoint(prediction: Any) -> tuple[float, float] | None:
    value = prediction.get("viewpoint") if isinstance(prediction, dict) else getattr(prediction, "viewpoint", None)
    if value is None or len(value) < 2:
        return None
    return float(value[0]), float(value[1])


def score_pins(
    predictions: list[Any],
    ground_truth: dict,
    match_radius_m: float = 0.3,
    sightings: list[Any] | None = None,
) -> PinScore:
    """Greedily assign one prediction per same-type ground-truth ladder."""

    ladders = [item for item in ground_truth.get("ladders", []) if item.get("is_ladder")]
    candidates = []
    for prediction_index, prediction in enumerate(predictions):
        ladder_type, x, y = _prediction_fields(prediction)
        for gt_index, ladder in enumerate(ladders):
            if ladder_type not in (None, "ladder") and ladder_type != ladder["type"]:
                continue
            pose = ladder["pose"]
            distance = math.hypot(x - float(pose["x"]), y - float(pose["y"]))
            if distance <= match_radius_m:
                candidates.append((distance, prediction_index, gt_index))

    used_predictions: set[int] = set()
    pin_tags: dict[int, str | None] = {}
    errors: list[float] = []
    for distance, prediction_index, gt_index in sorted(candidates):
        if prediction_index in used_predictions or gt_index in pin_tags:
            continue
        used_predictions.add(prediction_index)
        pin_tags[gt_index] = _tag(predictions[prediction_index])
        errors.append(distance)

    matched = len(errors)
    recall = matched / len(ladders) if ladders else None
    gt_tag_sets: dict[str, list[str]] = {}
    revisit_counts: dict[str, int] = {}
    reid_consistent = None
    if sightings is not None:
        grouped: dict[int, list[Any]] = {}
        exported_tags = {_tag(pin) for pin in predictions}
        reid_consistent = (
            bool(ladders)
            and len(pin_tags) == len(ladders)
            and None not in exported_tags
            and len(exported_tags) == len(predictions)
        )
        for sighting in sightings:
            _, x, y = _prediction_fields(sighting)
            matches = sorted(
                (
                    math.hypot(x - float(ladder["pose"]["x"]), y - float(ladder["pose"]["y"])),
                    index,
                )
                for index, ladder in enumerate(ladders)
            )
            if matches and matches[0][0] <= match_radius_m:
                grouped.setdefault(matches[0][1], []).append(sighting)
        for index, ladder in enumerate(ladders):
            gt_id = ladder.get("gt_id") or f"GT-{index + 1:03d}"
            tags = {_tag(sighting) for sighting in grouped.get(index, [])}
            gt_tag_sets[gt_id] = sorted(tag for tag in tags if tag is not None)
            # A consistent group must also agree with the one-to-one spatial assignment.
            if None in tags or tags != {pin_tags.get(index)}:
                reid_consistent = False
            viewpoints: list[tuple[float, float]] = []
            for sighting in grouped.get(index, []):
                viewpoint = _viewpoint(sighting)
                if viewpoint is None:
                    continue
                if all(math.dist(viewpoint, seen) >= 0.75 for seen in viewpoints):
                    viewpoints.append(viewpoint)
            revisit_counts[gt_id] = max(0, len(viewpoints) - 1)
    return PinScore(
        recall=recall,
        pin_error_m=sum(errors) / matched if matched else None,
        pin_error_max_m=max(errors) if matched else None,
        matched=matched,
        gt_count=len(ladders),
        prediction_count=len(predictions),
        unmatched_predictions=len(predictions) - matched,
        reid_consistent=reid_consistent,
        revisit_counts=revisit_counts,
        gt_tag_sets=gt_tag_sets,
    )
