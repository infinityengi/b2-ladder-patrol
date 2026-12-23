# Evidence guide

Run `make verify` from the repository root. No network or model is used.

| Files | Contents |
|---|---|
| [room-trials.json](room-trials.json) | Source revision, run IDs, exit status, recorded path, coverage and failed gates for all five layouts. |
| [room4/](room4/) | Per seed: recorded motion and stop reasons, reference and predicted XY coordinates in metres, tag, status, sighting frame and viewpoint, plus counts of reachable and viewed cells. Reduced from the original simulation outputs. |
| `seed0-scores.json` through [seed1-scores.json](seed1-scores.json) to `seed4-scores.json` | Original, unmodified score summaries. The current stricter identity rule reproduces them. |
| [ladder-001.json](ladder-001.json) | Three detector samples associated with one registry tag. |
| [cpu-navigation.json](cpu-navigation.json) | Modeled baseline and updated rehearsal. `make demo` runs the updated planner. |
| [public-boxes.json](public-boxes.json) | `bag`, `offset_ns` relative to bag start, and `truth`, `baseline`, `option_a` arrays of `[left, top, right, bottom]` pixel boxes. `truth` is the [model-assisted CVAT review](../docs/real-data.md), not blind ground truth. No images. |
| [real-detection.json](real-detection.json) | Pinned dataset revision, measured public subset counts and report-only three-recording totals. |
| [recordings.json](recordings.json) | Separate snapshot replay without verified poses. |

The [verifier](../scripts/verify_evidence.py) recomputes spatial matches, tag
agreement, revisits, coverage ratios and box counts. It applies the
[finalizer](../lp_mapping/finalize.py) gates to the recorded motion and
recomputed scores, then checks failure reasons, exits and that only seed 1
passed. It does **not** regenerate
the lidar grid, measure path length from video, run inference or rerun Isaac.
Full scoring rules: [architecture](../docs/architecture.md).

All five Isaac trial receipts recorded the following container image IDs,
in receipt order, and the same Fast DDS profile hash. These are identifiers,
not publicly downloadable image references.

```text
sha256:28daa7d020dea648667cb37e58dfbc0dc88bd95432a0c8ac5ad18c54319cce2d
sha256:89247148c4b1b5958a41ab0d4b5567887d128286888971dd66a1f34d7b209724
sha256:9439b9c4c49f29c38dcc9909a4dd23d4b59f69406e24649e87586bf93e30ce2f
d25af47bc687278d06f5954b98bc70b56a6439c80eb9860458bc0d5e9cf8824c  config/fastdds_udp.xml
```
