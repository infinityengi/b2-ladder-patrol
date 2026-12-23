"""Persistent, pose-indexed ladder identity registry."""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

Pose = tuple[float, float, float, float]
DEFAULT_COVARIANCE = [
    0.25, 0.0, 0.0, 0.0,
    0.0, 0.25, 0.0, 0.0,
    0.0, 0.0, 0.01, 0.0,
    0.0, 0.0, 0.0, 0.01,
]


@dataclass(frozen=True)
class LadderRecord:
    tag: str
    ladder_type: str
    pose: Pose
    covariance: tuple[float, ...]
    footprint: tuple[tuple[float, float], ...]
    observations: int
    height_m: float | None = None


class LadderRegistry:
    """SQLite-backed stable ladder IDs, merged by type and 2D distance."""

    def __init__(
        self,
        path: str | Path,
        merge_distance_m: float = 0.3,
        merge_yaw_tolerance_rad: float = 0.5,
        footprint_tolerance: float = 0.35,
        height_tolerance_m: float = 0.4,
    ):
        self.path = Path(path)
        self.merge_distance_m = float(merge_distance_m)
        self.merge_yaw_tolerance_rad = float(merge_yaw_tolerance_rad)
        self.footprint_tolerance = float(footprint_tolerance)
        self.height_tolerance_m = float(height_tolerance_m)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_schema(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ladders (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    tag TEXT NOT NULL UNIQUE,
                    ladder_type TEXT NOT NULL,
                    pose_json TEXT NOT NULL,
                    covariance_json TEXT NOT NULL,
                    footprint_json TEXT NOT NULL,
                    observations INTEGER NOT NULL,
                    height_m REAL
                )
                """
            )
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(ladders)").fetchall()
            }
            if "height_m" not in columns:
                connection.execute("ALTER TABLE ladders ADD COLUMN height_m REAL")

    @staticmethod
    def _pose(value: Iterable[float]) -> Pose:
        pose = tuple(float(item) for item in value)
        if len(pose) != 4:
            raise ValueError("pose must contain x, y, z, yaw (4 values)")
        if not all(math.isfinite(item) for item in pose):
            raise ValueError("pose values must be finite")
        return pose  # type: ignore[return-value]

    @staticmethod
    def _covariance(value: Iterable[float] | None) -> tuple[float, ...]:
        covariance = tuple(float(item) for item in (DEFAULT_COVARIANCE if value is None else value))
        if len(covariance) != 16:
            raise ValueError("covariance must contain a 4x4 row-major matrix (16 values)")
        if not all(math.isfinite(item) for item in covariance):
            raise ValueError("covariance values must be finite")
        return covariance

    @staticmethod
    def _footprint(value: Iterable[Iterable[float]] | None) -> tuple[tuple[float, float], ...]:
        if value is None:
            return ()
        return tuple(tuple(float(item) for item in point) for point in value)

    @staticmethod
    def _record(row: sqlite3.Row) -> LadderRecord:
        footprint = tuple(tuple(point) for point in json.loads(row["footprint_json"]))
        return LadderRecord(
            tag=row["tag"],
            ladder_type=row["ladder_type"],
            pose=tuple(json.loads(row["pose_json"])),  # type: ignore[arg-type]
            covariance=tuple(json.loads(row["covariance_json"])),
            footprint=footprint,
            observations=int(row["observations"]),
            height_m=None if row["height_m"] is None else float(row["height_m"]),
        )

    @staticmethod
    def _angle_difference(left: float, right: float) -> float:
        return (left - right + math.pi) % (2 * math.pi) - math.pi

    @staticmethod
    def _footprint_dimensions(footprint) -> tuple[float, float] | None:
        points = list(footprint)
        if len(points) < 2:
            return None
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        dimensions = sorted((max(xs) - min(xs), max(ys) - min(ys)), reverse=True)
        return dimensions[0], dimensions[1]

    def _compatible(self, row: sqlite3.Row, pose: Pose, footprint, height_m) -> bool:
        stored_pose = tuple(json.loads(row["pose_json"]))
        if (
            abs(self._angle_difference(pose[3], stored_pose[3]))
            > self.merge_yaw_tolerance_rad
        ):
            return False
        if height_m is not None and row["height_m"] is not None:
            if abs(height_m - float(row["height_m"])) > self.height_tolerance_m:
                return False
        stored_dimensions = self._footprint_dimensions(json.loads(row["footprint_json"]))
        new_dimensions = self._footprint_dimensions(footprint)
        if stored_dimensions is not None and new_dimensions is not None:
            for stored, new in zip(stored_dimensions, new_dimensions):
                if abs(stored - new) > self.footprint_tolerance * max(stored, new, 0.1):
                    return False
        return True

    @staticmethod
    def _fuse_pose(
        stored_pose: Pose,
        stored_covariance: tuple[float, ...],
        pose: Pose,
        covariance: tuple[float, ...],
    ) -> tuple[Pose, tuple[float, ...]]:
        variances = []
        means = []
        for index in range(4):
            matrix_index = index * 5
            old_variance = max(stored_covariance[matrix_index], 1e-9)
            new_variance = max(covariance[matrix_index], 1e-9)
            variance = 1.0 / (1.0 / old_variance + 1.0 / new_variance)
            if index == 3:
                delta = LadderRegistry._angle_difference(pose[index], stored_pose[index])
                mean = LadderRegistry._angle_difference(
                    stored_pose[index] + delta * variance / new_variance, 0.0
                )
            else:
                mean = (
                    stored_pose[index] / old_variance + pose[index] / new_variance
                ) * variance
            means.append(mean)
            variances.append(variance)
        fused_covariance = list(covariance)
        for index, variance in enumerate(variances):
            fused_covariance[index * 5] = variance
        return tuple(means), tuple(fused_covariance)  # type: ignore[return-value]

    def observe(
        self,
        ladder_type: str,
        pose: Iterable[float],
        covariance: Iterable[float] | None = None,
        footprint: Iterable[Iterable[float]] | None = None,
        height_m: float | None = None,
    ) -> LadderRecord:
        clean_pose = self._pose(pose)
        clean_covariance = self._covariance(covariance)
        clean_footprint = self._footprint(footprint)
        if not ladder_type:
            raise ValueError("ladder_type is required")

        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                "SELECT * FROM ladders WHERE ladder_type = ?", (ladder_type,)
            ).fetchall()
            matches = []
            for row in rows:
                stored_pose = json.loads(row["pose_json"])
                distance = math.hypot(clean_pose[0] - stored_pose[0], clean_pose[1] - stored_pose[1])
                if distance <= self.merge_distance_m and self._compatible(
                    row, clean_pose, clean_footprint, height_m
                ):
                    matches.append((distance, row))

            if matches:
                _, row = min(matches, key=lambda item: item[0])
                observations = int(row["observations"]) + 1
                stored_pose = tuple(json.loads(row["pose_json"]))
                stored_covariance = tuple(json.loads(row["covariance_json"]))
                fused_pose, fused_covariance = self._fuse_pose(
                    stored_pose, stored_covariance, clean_pose, clean_covariance  # type: ignore[arg-type]
                )
                stored_footprint = json.loads(row["footprint_json"])
                if not stored_footprint:
                    stored_footprint = [list(point) for point in clean_footprint]
                stored_height = row["height_m"]
                fused_height = height_m if stored_height is None else float(stored_height)
                connection.execute(
                    """
                    UPDATE ladders
                    SET pose_json = ?, covariance_json = ?, footprint_json = ?, observations = ?,
                        height_m = ?
                    WHERE tag = ?
                    """,
                    (
                        json.dumps(list(fused_pose)),
                        json.dumps(list(fused_covariance)),
                        json.dumps(stored_footprint),
                        observations,
                        fused_height,
                        row["tag"],
                    ),
                )
                updated = connection.execute(
                    "SELECT * FROM ladders WHERE tag = ?", (row["tag"],)
                ).fetchone()
                return self._record(updated)

            next_sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM ladders"
            ).fetchone()[0]
            tag = f"LAD-{next_sequence:03d}"
            connection.execute(
                """
                INSERT INTO ladders
                    (tag, ladder_type, pose_json, covariance_json, footprint_json, observations, height_m)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    tag,
                    ladder_type,
                    json.dumps(list(clean_pose)),
                    json.dumps(list(clean_covariance)),
                    json.dumps([list(point) for point in clean_footprint]),
                    height_m,
                ),
            )
            created = connection.execute("SELECT * FROM ladders WHERE tag = ?", (tag,)).fetchone()
            return self._record(created)

    def get(self, tag: str) -> LadderRecord:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM ladders WHERE tag = ?", (tag,)).fetchone()
        if row is None:
            raise KeyError(tag)
        return self._record(row)

    def all(self) -> list[LadderRecord]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM ladders ORDER BY sequence").fetchall()
        return [self._record(row) for row in rows]

    def create(
        self,
        ladder_type: str,
        pose: Iterable[float],
        covariance: Iterable[float] | None = None,
        footprint: Iterable[Iterable[float]] | None = None,
        height_m: float | None = None,
    ) -> LadderRecord:
        """Insert a new tag without trying to merge (the caller already decided identity)."""

        clean_pose = self._pose(pose)
        with closing(self._connect()) as connection, connection:
            next_sequence = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM ladders"
            ).fetchone()[0]
            tag = f"LAD-{next_sequence:03d}"
            connection.execute(
                """
                INSERT INTO ladders
                    (tag, ladder_type, pose_json, covariance_json, footprint_json, observations, height_m)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    tag,
                    ladder_type,
                    json.dumps(list(clean_pose)),
                    json.dumps(list(self._covariance(covariance))),
                    json.dumps([list(point) for point in self._footprint(footprint)]),
                    height_m,
                ),
            )
        return self.get(tag)

    def update(
        self,
        tag: str,
        pose: Iterable[float],
        covariance: Iterable[float] | None = None,
        footprint: Iterable[Iterable[float]] | None = None,
        height_m: float | None = None,
        count_observation: bool = True,
    ) -> LadderRecord:
        """Replace a tag's estimate (the caller fused the evidence) and count one observation."""

        clean_pose = self._pose(pose)
        with closing(self._connect()) as connection, connection:
            row = connection.execute("SELECT * FROM ladders WHERE tag = ?", (tag,)).fetchone()
            if row is None:
                raise KeyError(tag)
            connection.execute(
                """
                UPDATE ladders
                SET pose_json = ?, covariance_json = ?, footprint_json = ?, observations = ?,
                    height_m = ?
                WHERE tag = ?
                """,
                (
                    json.dumps(list(clean_pose)),
                    json.dumps(list(self._covariance(covariance))),
                    json.dumps([list(point) for point in self._footprint(footprint)]),
                    int(row["observations"]) + (1 if count_observation else 0),
                    height_m if height_m is not None else row["height_m"],
                    tag,
                ),
            )
        return self.get(tag)
