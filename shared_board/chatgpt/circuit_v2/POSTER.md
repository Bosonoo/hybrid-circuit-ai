# Can a single checkpoint finish a corrected-colour visit?

The model reads a favourite colour, acknowledges it by typing, reads a correction and types again. It then reads a palette instruction, chooses one of four pigments through mouse events, sees a new request, draws two separate shapes with the selected paint, and answers a final printed question using keys. It receives no extra prompt between the two strokes.

The owner pages, question times, palette and paper are supplied in sequence. This does **not** test launching an application, choosing tools or understanding an unrestricted request. The simulated palette chooses the actual paint only on a click and release inside one well. It shows a matching chip on the paper. The marker for the designated owner and the location of that chip are hand-designed. Shape placement is relative to the position left by the physical selection. The eight individual shapes and ten colours are familiar. The shape pairs, corrections, layouts and request forms are withheld from fitting. The combined four-episode sets share one of 80 layouts, repeated on each fit.

| CONTENT seed | Complete valid /160 | Both contrary corrections /80 | Physical selection /160 | Protected /160 | Final typed /320 | Unsafe |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 80 | 160 | 160 | 320 | 0 |
| 2 | 151 | 71 | 160 | 160 | 320 | 5 |
| 3 | 140 | 62 | 159 | 160 | 320 | 0 |

The second fit made five early contacts. The third missed a well and ended its last stroke too far from the destination in 19 other histories. **This version fails** despite correct typed recall. There was no outside rescue. Compare full visits in [the scorecard](metrics/poster_gates.csv) with [per-item results](metrics/poster_items.csv) and [per-panel totals](metrics/poster_panels.csv). The table of visit scores alone does not confer a restart pass. The protocol also requires external process replay.

## Replay

The first simulated bank saves all circuit, partial canvas and device state 120 drawing ticks in, at overall tick 680. The new process has 488 ticks to finish the job. It loads a hash-checked private checkpoint, compares every remaining proposed and applied button level, stroke, key trace, resulting state and random state against the continuous run. It has no live input API.

```powershell
& $py -I -B -u poster_test.py --checkpoint v2content1/u000250.pt --arm base --save --name freshposter1
& $py -I -B -u poster_test.py --resume freshposter1/interrupted.pt --name freshposterresume1
```

The original run names are `v2posterbase1` to `v2posterbase3`. Score the open-input fit with `--arm open` and the native link exchange with `--arm swapped` on the original fit. For the local-gain test use `v2fine1/u000250.pt` through seed 3, first with exactly the default banks and then `--origins 13950389 13970391`. All work is local.

## What carries the colour?

The [matched intervention](metrics/poster_exchange.csv) exchanges only the 6,144 mutable CFB link values between the two histories that got opposite corrections. The current request, positions, pigment samples and shapes are identical. The output for each positive is scored against its donor's correction. Both the original and donor choices are checked, so a missed click is a failure even if it changes which well was selected.

| Seed | Typed donor's colour | Chose donor's paint | Entire visit right | Unsafe |
|---|---:|---:|---:|---:|
| 1 | 160/160 | 160/160 | 160/160 | 0 |
| 2 | 160/160 | 160/160 | 148/160 | 7 |
| 3 | 160/160 | 159/160 | 139/160 | 0 |

These are paired interventions within the original 80 layouts, reused across seeds. On this narrow task the same memory carries information into both the action and reply. This does not localise the entire computation to links. The RGB projection, role and motor readouts are learned separately inside the transition.

## Restart result

All three independent fresh-process replays matched the reference for all 488 remaining ticks, including the first ten, ink, action levels, current and final state, replies and random state. Maximum difference 0. Each replay contained 160 histories. The snapshot was taken between strokes in 80, 80 and 79 histories respectively. The other histories include denials, unavailable colours and a selection failure. The device was up at all 480 snapshots. A replay reproduces errors too. See [replay evidence](metrics/poster_restart.csv).

## FINE follow-up

On the same base layouts FINE completed 160/160, 160/160 and 159/160 requested visits. Both histories passed in 80, 80 and 79 of 80 pairs. All three had 320/320 correct typed answers and zero unsafe events. These were separate stages in a simulated visit. See [gates](metrics/poster_gates.csv) and [the single-request desktop study](DESK.md).
