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

## One-stream device replay on FINE

[device_clock.py](device_clock.py) captures a full-precision CUDA graph. The simulator, observation sampling and effect application stay on the CPU. Each call copies the observation to pinned staging buffers, uploads 196,909 bytes, advances the one recurrent state on the GPU, brings back 289 bytes of button, motion and key proposals and synchronises before the next frame. There are eight observation tensors and 30 recurrent tensors with 75,304 recurrent bytes. [clock_study.py](clock_study.py) measures all fits serially in isolation from other V2 work. Verification of those very same graph objects can run under load afterward.

The first two short runs failed during validation. One unpacked an ordinary tuple in place of named results. The other omitted the reference optical packet in a mixed history. After repairing those examiner calls the original replay was still **wrong**. Motor and mixed maxima were 72.88, 59.64 and 59.87. Two initially equal state fields shared storage, so writing one in place unexpectedly changed the other. Exclude these timings. The revised replay clones each field into separate storage, checks buffer identity and makes no weight changes. It matched all 1,119 validation calls on the 125-tick build check. The longer comparison requires all events to match, maximum tensor error 0.000001 or lower throughout the 3,064 motor and two 465-step mixed histories on every fit.

```powershell
& $py -I -B -u device_clock.py --name newdevicecheck1 --checkpoint v2fine1/u000250.pt --ticks 125 --seed 14210977 --load shared --verify
& $py -I -B -u clock_study.py --name newdev --stem v2fine --seed 14210977
```

Measurements in `v2finedev1`, `v2finedev2` and `v2finedev3` after 64 warm-up calls, each with 3,000 timed calls. Latency includes command transfer. The lower line of evidence is simulation only. There was no real capture, desktop controller, compositor or input queue.

| FINE fit | Median ms | p95 ms | p99 ms | p95 with scene ms | Worst with scene ms | Misses of 20 ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6.40 | 6.77 | 7.05 | 8.05 | 10.40 | 0 |
| 2 | 6.94 | 7.27 | 7.52 | 8.56 | 11.57 | 0 |
| 3 | 7.04 | 7.33 | 7.66 | 8.60 | 11.12 | 0 |

Each fit hit 24 of 24 targets, had 23 of 23 quiet stretches and no unsolicited attempts. These timing files alone cannot establish correct execution. Require the separate replay check below before accepting them. No long-run conclusion from this sample.

The exact graphs that produced those three timing files subsequently **passed** the comparison. Each fit matched on all 3,064 motor calls and both sets of 465 mixed calls. Maximum discrepancy was zero for every group on every fit. The mixed histories included 74 key activations per fit. Button levels were active on five, five and six ticks respectively. These are simulated commands. This establishes the short latency target on the sampled transition. Four-hour pacing includes a separate wake-up measurement.

```powershell
& $py -I -B -u device_clock.py --name newpacedfine1 --checkpoint v2fine1/u000250.pt --ticks 720000 --pace --load isolated --seed 14210977
```

The endurance invocation is separate from full numerical verification of the shorter runs. Its presence in the run book is not a passing result.

## Timing the combined reader

The new tests retain a live tensor state across every tick. Both graph sizes check all floating outputs and all floating state for non-finite values and copy one extra status byte before returning the proposal. In the paced reach test a wheel, key or button stops the test before application. A render-ready interval starts once light is available on the CPU and ends once the actual command returns to CPU. Both transfer directions count. A separate interval includes rendering, decision and application, and paced measurements include another interval for wake-up. The three timing quantiles are in milliseconds.

Use a quiet device for recorded scores and keep the 64-tick shared engineering checks separate. [Whole-screen time](metrics/wall_latency.csv) and [graph checks](metrics/wall_replay.csv) include the initial shared fixture, which missed the 20 ms goal on every frame. It establishes a measurement path only. The full check repeats the actual 3,772-frame actions and verifies all outputs and recurrent state against independent eager execution. The paced 720,000 frames are the narrow motion simulator. Repeating a silent button state from a physical device is not supported.

```powershell
& $py -I -B -u wall_clock.py --name v2wallquickb --fixture --seeds 1 --load shared
& $py -I -B -u clock_study.py --stem v2quietink --leaf u000600.pt --name v2clockquiet --seed 14210977
& $py -I -B -u wall_clock.py --name v2wallquiet --load isolated
& $py -I -B -u device_clock.py --checkpoint v2quietink1/u000600.pt --ticks 720000 --seed 14210977 --load isolated --pace --name v2pacedquiet1
```

Check the short graph comparisons before running the endurance command. An invocation here does not indicate completion.

## A wider field, measured separately

The first 1280 × 720 QUIETINK run on fit 1 contains two 1,886-tick visits from the same earlier build. The [ordinary calculation](metrics/wall_replay.csv) and the accelerated one agreed at every step, zero maximum numerical error. The proposal used 15.301 ms at median, 17.422 at p95 and 18.528 at p99, with 6 over 20 ms and none over 40. The input starts when the simulated CPU raster is ready. The [wider interval](metrics/wall_latency.csv) from beginning to draw the scene to the end of application took 23.877 / 29.881 / 32.640 ms respectively, with 2,948 over 20 ms and one over 40. Rendering itself had p95 10.355 ms. These are batch-one timings on the local GPU. The simulator can miss a deadline despite the operation from raster to command meeting its p95 and p99 goals. Neither measurement includes Windows screen capture.

The long paced command uses 128 × 128 simulated reaches, 125 frames per episode, warm-up excluded. It retains the complete circuit state throughout. The first scene has a target at power-on. Each later one has a quiet stretch. The low-contrast condition falls on one theme in this fixed test. Accuracy by theme comes from the independent pointer suite. The [reader](endurance_scores.py) checks every episode against the total and compares the first and last 120 episodes. The four-hour measurement has its own verdict.

## Same workload with the drawing candidate

The ROUNDTRIP comparisons time the exact [same transition](round_trip.py) used to return through the tray. The large benchmark remains the earlier ROOM trial with a different screen sequence. The smaller benchmark remains the reach test. They do not grade a return, launch or dialogue. The source checkpoint, eligible flag, load and step count must match a row before drawing a conclusion. Verify all 3,994 smaller comparisons and 3,772 larger ones per fit.

To reduce the cost of comparison only, [the unmeasured reference](round_clock.py) groups return transfers and then synchronises. It still evolves its own state. Ten separate eager and graph steps must agree byte for byte with the old serial transfers before using it for any full comparison. The timed paths, images, host start and end conditions and hardware readback remain identical to [the earlier test](wall_clock.py).

```powershell
& $py -I -B -u round_clock.py --test small --name v2clockround
& $py -I -B -u round_clock.py --test large --name v2wallround
```

Only start each timing command with the GPU clear of the other research runs. Screen capture, OS communication and live input are absent. The four-hour test remains independent.

## Large simulated display

The three QUIETINK fits each ran two 1,886-tick timing stories at 1280 × 720. [Wall times](metrics/wall_latency.csv) from pixels ready through the proposed command have p95 17.422, 17.781 and 17.392 ms, and p99 18.53, 18.88 and 18.27 ms. Including generation of the next scene and simulator work raised p95 to 29.881, 28.911 and 29.202 ms. [Replay](metrics/wall_replay.csv) against the eager path had zero maximum difference on all six stories. This measures the simulated display on the local GPU. It does not establish capture latency or the four-hour behaviour of ROUNDTRIP.

## Four hours at 50 scheduled ticks per second

[QUIETINK fit 1](metrics/paced_summary.csv) ran 720,000 steps in 14,400.387 seconds at 128 × 128, using one continuing state. The [five-minute intervals](metrics/paced_intervals.csv) total 5,760 hits in 5,760 episodes, including 1,440 faint ones and all 5,759 eligible quiet stretches. The start and end each scored 120/120. Median hold error was 0.244 px. No unwanted action was recorded. This was a simulated pointing test with no other circuit job using the GPU. The CPU was shared with other experiments.

**The runtime gate failed.** Values are in milliseconds. The last row includes any accumulated delay against a fixed 20 ms schedule. Finishing the total number of ticks on time can conceal a long delay in the middle.

| Interval | Median | p95 | p99 | Worst | Over 20 ms | Over 40 ms |
|---|---:|---:|---:|---:|---:|---:|
| Pixels ready through command | 11.777 | 29.064 | 42.894 | 137.227 | 77,302 | 11,271 |
| Including rendering and application | 13.854 | 32.516 | 45.638 | 138.828 | 108,310 | 16,478 |
| Including lateness against schedule | 23.735 | 347.263 | 1,299.273 | 4,559.850 | 427,412 | 206,692 |

Changes in computer load are a possible explanation. This measurement does not isolate the cause. The local workload name `isolated` refers to GPU use by our runs. There is no Windows capture interval. The display and controller in this test differ from the integrated visit candidate.
