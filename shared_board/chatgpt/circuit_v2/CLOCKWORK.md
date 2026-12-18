# Full one-stream transition on the local CPU

[The test](tensor_clock.py) loads the same private checkpoint into one CPU process with one tensor thread. It traces a single tick at batch one and builds an in-memory graph. No command tape, task cache or saved second network is involved. The measurement includes network execution and the device proposal. A second measurement includes rendering the 128 × 128 simulated input and applying the action. The trainer and GPU model are unchanged. Local CUDA experiments were active concurrently. No actual display, input device or host event queue was sampled.

A limited graph can silently freeze some branches. This test starts independently from the original one-tick state, runs eager and traced versions with separate evolving tensors, and checks every output, every recurrent element and the raw button, key and wheel levels. The frame and the physical simulator trajectory are shared. The comparison includes ordinary reaches and two different printed-page, stale-frame, colour and drawing histories. These observations do not prove equivalence for every possible application. Check the three tracing warnings about API lifetime and the 17 tracer messages in the private build counts before porting. Keep the graph strictly to the fixed batch, dtype, device and camera shape. Never use it for learning.

## Short benchmark

| Seed | Median ms | p95 ms | p99 ms | Host misses of 3,000 | p95 including scene | Scene misses |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 15.69 | 21.58 | 24.75 | 298 | 22.68 | 439 |
| 2 | 14.50 | 18.80 | 22.77 | 102 | 19.68 | 131 |
| 3 | 14.34 | 18.71 | 22.11 | 86 | 19.67 | 131 |

Each reached 24/24 with 23/23 quiet stretches, zero unwanted presses, keys or wheel actions. None exceeded 40 ms. Fit 1 fails the registered 20 ms p95. The graph setup and every warmup are excluded from the timing quantiles. The [summary](metrics/clockwork.csv) includes preparation time, agreement and the original 125-tick build check. There are 38 input tensors, of which 30 are recurrent. The last long benchmark used a different, older model.

## Commands

Run from the V2 directory with the [handoff](HANDOFF_FOR_CLAUDE.md) environment. Repeat for each seed with a fresh name. The CPU model is reloaded, not restored from a stored executable graph.

```powershell
& $py -I -B -u tensor_clock.py --checkpoint v2pigment1/u000250.pt --mode graph --ticks 125 --verify --name localclockcheck1
& $py -I -B -u tensor_clock.py --checkpoint v2pigment1/u000250.pt --mode graph --ticks 3000 --verify --name localclockgraph1
```

All three fits agreed exactly over 3,064 motor tick comparisons (including 64 warmup) and 930 further calls on two mixed histories in each process. Use `& $py -I -B -u tensor_clock.py --checkpoint v2pigment1/u000250.pt --mode plain --ticks 3000 --verify --name localclockplain1` for the one registered execution revision. Keep the complete warmup and agreement checks.

## Disabling the executor optimisations

The plain executor did not give the expected saving. On separate runs with concurrently changing local load it took median 25.56 / 24.22 / 37.15 ms, p95 37.01 / 32.94 / 47.74 ms and p99 42.77 / 37.09 / 55.62 ms. Misses of 20 ms were 2,676 / 2,752 / 2,997 of 3,000. Each of the three versions was exact to the tensor on its 3,994 eager comparisons and scored 24 hits with 23 good quiet spans. Retain the optimized graph for the new comparison. No four-hour claim for a newer checkpoint follows from any of these short measurements.
