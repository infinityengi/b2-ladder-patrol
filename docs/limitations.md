# Limits and next experiments

**This is a mapping prototype, not an inspection system.** A tag says where
the system thinks a ladder is. It says nothing about a ladder's condition.

| Observed limitation | Next experiment |
|---|---|
| Two layouts exhausted sensor recovery, two stopped at the simulated motion veto. | Save the grid, heading and swept footprint at rejected plans. Replay these decisions before changing the planner; retain vetoes and time limits. |
| The passing run contained four extra pins. Three were provisional. | Separate candidate confidence from publication. Keeping only cross-view candidates reduced the five-layout total from 15/20 matches to 9/20, despite retaining all four on seed 1. Measure the trade-off on unseen layouts. |
| Option A often returns two overlapping boxes for one stepladder. | Suppress boxes contained in a larger one, then re-score the same 150 frames and a new session. |
| Option A proposed the initial boxes for the [CVAT study](real-data.md). | Label new sessions without model proposals, include negative scenes and compare both configurations on the same blind annotations. |
| Zero localized frames in the offline image replay. | Validate extrinsics, clock offsets and pose coverage on synchronized recording windows before claiming spatial accuracy. |
| The reconstructed heightfield overfilled free space. | Compare held-out ray ranges and separated camera sequences. Evaluate geometry separately from rendering quality. |

A later reverse-recovery experiment (`60c9be4`, run
`room2-20261222T123652Z-3069329`) also stopped without recovery. It covered
63.40% over 4.254 m. Its trajectory diverged from the original seed 2 run;
the outcome cannot be attributed solely to the patch. It is **not** a
replacement for the [published series](submission/b5-results-20261222.md).

The `site-12` generator and optional scan conversion do not establish a
multi-world patrol benchmark. A larger study needs multiple independent
layouts per world, matched error, recall, precision, revisits and failures.
The only pose source used for the CPU rehearsal is simulated.

There is no demonstrated sticker reading, targeted inspection, defect decision,
filled form, site-wide reporting or hardware adapter. No test here
establishes real-world stopping behavior or safe physical operation.
