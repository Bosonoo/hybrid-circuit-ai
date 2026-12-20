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
