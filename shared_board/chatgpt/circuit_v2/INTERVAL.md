# Elapsed time or number of ticks?

The earlier MT timing study used a fixed 20 ms tick. The two L2 fits named all 20 practised pauses. The two GRU fits scored 10% and 5%. All four scored zero beyond two seconds. A fixed tick makes time and tick count proportional. These are the archived results at `874ce12` in `lane_bench/results/maths_time/digest.txt`, independent of V2.

## A frozen V2 experiment

[INTERVAL](interval.py) uses each of the three actual DOCK cores. First, the original character input sees the start letter s. The core then runs with zero sensor current and no character. There are two arms.

- **Fixed** advances four times by 5 ms on every frame regardless of its length.
- **Measured** scales those four RC integrations to span the observed interval. Layer one and character input remain held during silence. The loop still reads once per frame.

A 405-number linear readout predicts seconds from layer four. We fit it only on the 20 ms schedule with that same s cue, at the twenty 100 ms marks through 2 s. It never reads an absolute time, a frame index, the requested delay or the previous prediction. Its sole input is the layer voltage. Only the scorer knows when the time should have expired. Every jitter sequence has samples at the 100 ms marks, with 3–7 or 3–8 fresh intervals between them.

| Frames | Fixed, out of 20 | Measured, out of 20 | Measured long, out of 10 | Deadlines within 20 ms, out of 9 |
|---|---:|---:|---:|---:|
| 20 ms | 20 / 20 / 20 | 20 / 20 / 20 | 5 / 10 / 5 | 9 / 6 / 8 |
| 10 ms | 0 / 0 / 0 | 20 / 20 / 20 | 5 / 10 / 5 | 9 / 6 / 8 |
| 25 ms | 1 / 1 / 2 | 20 / 20 / 20 | 5 / 10 / 5 | 5 / 6 / 7 |
| Jitter to 7 | 10 / 9 / 10 | 20 / 20 / 20 | 5 / 10 / 5 | 8 / 8 / 7 |
| Jitter to 8 | 5 / 5 / 5 | 20 / 20 / 20 | 5 / 10 / 5 | 6 / 4 / 5 |

Entries are fits 1, 2 and 3. The first two columns count estimates rounding to the correct 100 ms bin. The fourth counts the first crossing of a requested threshold, including any premature crossings. A reading of 199.99 ms at the correct moment may delay an action by a full frame. There is no interpolation or post-hoc offset. [Raw readings](metrics/interval_estimates.csv) · [Deadline crossings](metrics/interval_crossings.csv) · [All controls](metrics/interval_panels.csv)

All three pairs agreed exactly with the unchanged implementation at nominal cadence. The midpoint state serialised at 900 ms gave an exact continuation in memory. Silent time left the character key, link bank and the two held text voltages unchanged. This diagnostic does not prove a process restart of a full device session.

**Every fit fails.** Replacing the start letter with t led to zero out of twenty on every measured schedule. Prefixing the s with “Hello.” gave 0, 3 and 0. A single initial condition can map cleanly to elapsed seconds while different initial conditions produce completely different trajectories. The second fit did better than predicted on the long test. No matched GRU claim follows from this probe. It also gives the live model no timing output.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u interval_test.py --checkpoint "v2dock$s/u001000.pt" --name "v2interval$s"
}
& $py -I -B interval_scores.py
& $py -I -B test_interval.py
```

## Matched timing study

[BEAT](beat_cell.py) isolates the update law in three small recurrent cells. All three have 24 state values, the same 2,526 learned scalars and paired initial coefficients. They have no connection to the live companion. The first cell has high, low and midpoint conductances. With g the total conductance, the voltage approaches (high − low) / g by a factor 1 − exp(−k g Δt). The plain GRU interpolates once per input. The elapsed-aware GRU raises its retain gate to Δt measured in units of 20 ms. All receive the measured interval, including the ordinary GRU. Initial retention at zero current is 0.9 in every arm.

Two pulses carry independent analogue delays, 200 ms per digit. [The simulator](beat_world.py) also emits flashes, signed movement and an irrelevant changing current. All outputs are taught at each available step. They are elapsed seconds, two remaining times, the digit sum, number of flashes and signed distance. The circuit receives no target time series or feedback from the grader. Threshold crossings, misses, order, arithmetic and movement are scored from the uninterrupted test trajectories. Counting these synthetic flashes or adding scalar digit intensities does not establish reading numbers or doing written maths.

Each fit uses 600 Adam updates of 32 new streams of 121 frames, step size 0.003 and clipping at one. The first curriculum has a constant 20 ms interval and the second uses 10–30 ms. Held digit pairs satisfy (a + 2b) mod 4 = 0. The same histories are replayed across all five schedules. The reverse and fixed-integration arms are separately reported. Data hashes, exact replay of the next ten updates from 300, test histories and wall time are retained in the local run folders. A missing crossing counts as a miss. No fine tuning on held labels.

```powershell
& $py -I -B test_beat.py
foreach ($course in 'base','vary') {
  $opts=@()
  if ($course -eq 'vary') { $opts+=@('--mixed') }
  foreach ($s in 1,2,3) {
    foreach ($a in 'rc','gru','scaled') {
      & $py -I -B -u fit_beat.py --arm $a --seed $s @opts --name "v2beat$course$a$s"
    }
  }
}
& $py -I -B beat_scores.py
```
