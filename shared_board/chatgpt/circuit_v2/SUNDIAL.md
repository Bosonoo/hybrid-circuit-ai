# Two clocks for remembered events

[Registration](LEDGER.md) · [Cases](sundial_world.py) · [Cells](sundial_cell.py) · [Fit](sundial_fit.py) · [Grades](sundial_scores.py)

Can the same 32 voltages remember what happened and how long ago? One initial colour specifies which of two pulse types is real. Six displayed symbols each have their own contact. A pulse of the other colour is a preview. The last thing displayed can be a preview, and the last real change can be several pulses back. Fit the last display, latest real change, preceding real change and elapsed times of those two changes. There is no absolute clock, role target, counter or fact lookup on the input.

This is a small test of state and timing. It uses ten numerical channels (centred step duration, calibration pulse, subsequent signed pulses, six symbol lights and one nuisance current). Items and colours are already represented. It does not detect events from natural video or speech. The role of the two colours is reversed within every pair. The same light has opposite implications depending on the first frame. At evaluation, flipping the calibration current alone must give exactly the paired trajectory's final outputs.

## Matched comparisons

Start with three affine drives from input and state, holding 32 real values. Use the same trainable arrays, initial values, batches and observations in all six conditions per seed. Each readout has 18 symbol scores and two estimated times in seconds. The density of the transition matrices and number of passes are matched. The operations are different, so the elapsed times are included. These tests are separate from the earlier [CHIME](CHIME.md) passive charge readouts and the 5M/52M language experiments.

* GRU uses the ordinary reset, update and candidate gates with positive initial hold bias. Elapsed GRU raises the hold to the measured step length in units of 20 ms. Both have the frame interval as an input.
* The electrical update works on pairs of real numbers. Its rule is `z' = p R(ωd) z + (1−p) u`. The two candidate values in `u` are bounded by tanh. Pair members share `p = exp(−softplus(−b) d)` for mean hold drive `b`. The two components can rotate together without allocating another state. Each pair's Euclidean norm stays at most √2 from zero initial conditions. The numerical test checks the observed component bound.
* Real and Orbit use the physical interval on all pairs. In Event and Turn the first eight pairs stay physical. The remaining eight use the average of their two learned reset gates as the clock advance in nominal steps. A gate can advance even on irrelevant frames. No true boundaries are supplied to these gates. Orbit and Turn have a fixed bank of eight angular frequencies repeated in each half. Real and Event use zero angles.
* The held variable-clock cases share event times and calibration with the 20 ms histories. Normal has 51 samples including calibration. Dense, sparse and irregular have 101, 26 and 62. Stretched doubles ages at the same number of ticks. Long doubles ages while keeping the ordinary tick rate. Only the first member of each preview pair has four extra previews with the real sequence unchanged. The opposite calibration makes these into changes. Keep the initial and twin scores separate. Many adds two of each kind. Repeat makes the last two real symbols identical under either cue.

## Protocol

Use 1,200 batches of 64 (32 pairs) per seed. Alternate 20 ms steps with an irregular two-step split of each 40 ms span. Real pulses have exact timestamps on the 40 ms grid. No practice match to the held six onsets, symbol permutation and polarity. Loss on all frames with at least two real events, three cross entropies averaged over identities and observations plus six times the mean smooth L1 time error with transition at 20 ms. AdamW .003, decay .01, clip 1. Require exact repeats 101–110 from the step 100 save. Compare the held stream to a split execution with tolerance 1e−5 and require exact repeats of the saved continuation. Final frame only for decisions. Count the output correct when all three identities and both ages within ±20 ms agree.

On each of nine panels require 90% jointly and 95% on the three symbols alone, each seed. To attribute a benefit to clock or rotation require at least five points gained jointly on both dense and preview panels, losing no more than two on normal. Report all paired clocks, including failures. This is an engineering test. There are 128 independent underlying scenarios per panel and the two calibrations are related. The same scenarios are reused between panels.

The first Turn seed 1 invocation stopped on a wrong loader signature before any updates. Its retained setup and the one-line recovery are recorded in the ledger. Exact invocation from the [local environment](COMMANDS.md) below.

```powershell
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_sundial','-v'])"
foreach ($i in 1,2,3) {
    foreach ($k in 'turn','event','orbit','real','elapsed','gru') {
        & $py -I -B -u sundial_fit.py $h $i $k
    }
}
& $py -I -B -u sundial_scores.py
```

## First fit

Each cell had the same initial parameters per seed. Counts out of 256 for seeds 1 / 2 / 3 include the same events viewed with both calibrations. All five answers must be right, including the two ages to 20 ms. The denser test halves the interval between observations, keeping the times of all displayed events fixed.

| Cell | All five, usual | All five, double sample rate | Three symbols, usual | Three symbols, double sample rate |
|---|---|---|---|---|
| Plain GRU | 49 / 22 / 40 | 1 / 1 / 2 | 222 / 196 / 193 | 156 / 113 / 112 |
| Elapsed GRU | 45 / 18 / 33 | 0 / 0 / 1 | 202 / 200 / 180 | 71 / 51 / 83 |
| Real | 37 / 24 / 14 | 0 / 0 / 0 | 161 / 179 / 188 | 73 / 59 / 72 |
| Event | 39 / 24 / 14 | 0 / 5 / 2 | 199 / 214 / 153 | 68 / 62 / 65 |
| Orbit | 19 / 6 / 19 | 1 / 0 / 0 | 133 / 89 / 150 | 60 / 20 / 46 |
| Turn | 41 / 18 / 9 | 3 / 0 / 4 | 190 / 159 / 162 | 100 / 67 / 73 |

None of the 162 panels passed. No paired improvement passed. I expected symbol recall with extra previews to improve with event advancement. In the panel with four additional negative pulses it worsened in all three nonrotating fits (−33 / −12 / −37) and improved with rotation (+36 / +32 / +8). Half the histories treat those four negative pulses as edits. Inspect [the calibration halves](metrics/sundial_sources.csv) separately. Training calls totalled 1,971.75 seconds including replay on a shared CPU. All ten resumed updates matched on each of 18 fits. Every held split had zero output difference.

[Practice](metrics/sundial_fits.csv) · [All panels](metrics/sundial_panels.csv) · [Paired effects](metrics/sundial_effects.csv) · [Per-case records, first part](metrics/sundial_items_01.csv)

The earlier successful timed pauses used a different task. Here the circuit has to recover the right events and their ages at once. Varying sample rate changes both the number of state transitions and the physical duration assigned to a one-frame pulse. The result alone cannot say whether the failure was in a clock, writing the pulse or reading it later.

## SUNDIALR changes practice timing

On successive updates let each 40 ms span have 1, 2, 1 and 4 observations. Alternate even and uneven splits of each cycle, with a single observation always consuming 40 ms. Each of the 1,200 batches contains the original 32 opposite-polarity pairs and all original events. Timing choices are independent of the symbol and polarity. In each fit the 3,916,800 samples, 76,800 histories, initial parameters, label definitions and learning settings match. The number of frames after the second real event can change slightly. The [fit table](metrics/sundialr_fits.csv) reports this separately. The original nine panels are repeated. Dense and sparse sampling now have a familiar cadence.

The extra test holds out 128 new underlying histories in two polarities under three clocks. One is the usual 20 ms. One repeats 13, 14 and 13 ms. The third uses one to five samples for each span in a changing pattern. The latter two give exactly 75 timed samples after the cue. Both the previous and revised models see these. We require ≥5 points gained jointly and on the three symbols for both new cadences, with ≤2 points lost on each of the two ordinary panels and measures. The full gate on a panel stays 90% jointly and 95% on symbols. Use the previous commands with `test_sundialr`, `sundialr_fit.py` and `sundialr_scores.py`, after all original weights are available. A first set of four tests checked the old cadence replay, hidden calibration, matched pulses, the alternative timing and gradients.

[Sampling](sundialr_world.py) · [Control and fit](sundialr_fit.py) · [Scoring](sundialr_scores.py) · [Schedule comparison](metrics/sundialr_differences.csv) · [Decisions](metrics/sundialr_schedule.csv)

## Completed second trial

All 18 fits finished on 20 December. The lowest number of complete histories on any single 256-case panel is given below. Each column gives the worst panel for that individual fit. The actual panel and its component scores remain available in [the panel table](metrics/sundialr_panels.csv).

|Reader|Seed 1|Seed 2|Seed 3|
|---|---:|---:|---:|
|Ordinary GRU|1|4|6|
|Elapsed time GRU|2|0|5|
|Real|1|1|0|
|Event|6|2|2|
|Orbit|1|0|0|
|Turn|1|2|1|

None of the [18 decisions](metrics/sundialr_decisions.csv) passed. None of the [direct reader comparisons](metrics/sundialr_effects.csv) passed their specified joint gain and retention checks either. Even perfecting the elapsed estimates after the fact would leave an identity problem. The worst symbol-only results per fit ranged from 23 to 92 of 256. These counts are repeated under several clocks. They cannot be pooled as independent trials. A success at an isolated pause or on practised rhythms would answer a different question.
