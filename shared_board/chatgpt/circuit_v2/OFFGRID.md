# Two deadlines between frames

The [registered experiment](LEDGER.md) used both frozen [CHIME](CHIME.md) fits and all their controls. There is no fine tuning here. Every test plays one of 128 new pairs of requests on all five clocks, with distractors. All fits see the same stories. Times use real intervals in a synthetic input, with no actual waiting. This is a laboratory test of the 24-value recurrence. The companion has yet to earn credit for acting on a time request.

## What timing the circuit gets

Each input contains the current gap, two request indicators and amplitudes, a flash, a signed step and noise. The value requested is between 215 and 1,799 ms and never a multiple of 5 ms. It is conveyed as a continuous amplitude in the same units as the original 200 ms multiples. The cue is effective on arrival. One request comes first, the other after 75–435 ms rounded up to an observation. Other groups add 145–355 ms before the first request or swap the order while keeping the durations. For irregular sampling each example independently shuffles a symmetric collection of intervals with the correct 3,600 ms total.

No action may be placed between frames. Starting at the respective cue, take the first non-positive voltage for each timer. Both first crossings must be within 20 ms. A second test requires the nearest possible sample for both, with both tied samples admissible. Readout signs before the cue are ignored by the examiner. This is an advantage relative to a deployed hand that must avoid early actions without being told when the question starts.

## Original cue order

Number meeting the joint 20 ms tolerance out of 128 histories. The three fits are shown in order. The final column is the number the revised charge circuit put on the closest possible pair of samples.

| Clock | Possible | Original charge | Revised charge | Revised compensated GRU | Closest on both |
|---|---|---|---|---|---|
| 10 ms | 128 | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 90 / 98 / 93 |
| 20 ms | 128 | 125 / 125 / 125 | 128 / 128 / 128 | 128 / 128 / 128 | 113 / 113 / 114 |
| 25 ms | 128 | 79 / 79 / 79 | 128 / 128 / 128 | 128 / 128 / 128 | 100 / 101 / 98 |
| 7–33 ms | 128 | 87 / 87 / 86 | 121 / 121 / 121 | 122 / 121 / 121 | 88 / 88 / 87 |
| 10–50 ms | 119 | 54 / 53 / 54 | 84 / 85 / 84 | 84 / 86 / 84 | 76 / 75 / 74 |

The 20 ms schedule alone met the stricter test in every fit. On 10–50 ms frames, nine pairs were impossible at the original tolerance. In fit 1 another 35 pairs were possible but missed. Average signed error there was +7.58 ms on A and +9.92 ms on B. The revised charge results with a prelude were 128 / 128 / 128 on each fixed clock, 126 / 126 / 126 on the tighter jitter, 85 / 88 / 85 on the wider. The prelude was less damaging than I predicted. Reversing the two start events on the 20 ms clock cut joint successes to 73 / 74 / 73. The first crossing loss even hurt compared with the original 86 / 92 / 95 reversed.

The fastest schedule exposed an independent failure. Fit 3 missed all 128 counts and distances in the ordinary group despite perfect timing within tolerance. The other fits recovered all 128 of each. The same charge recurrence had worked on shorter streams. [The amplitude diagnostic](headroom.py) checks for contact with a voltage limit.

[Scorecards](metrics/offgrid_panels.csv) · [All nine alternatives](metrics/offgrid_summary.csv) · [Example misses](metrics/offgrid_misses.csv) · [Trial generator and scorer](offgrid.py) · [Independent recount](offgrid_scores.py)

## Reproduction

Use the private checkpoints created by both CHIME versions and their restarts. The [setup](COMMANDS.md) keeps them out of Git. The two new checks use synthetic signals.

```powershell
& $py -I -B -m unittest discover -s . -p 'test_*.py' -k test_offgrid -k test_headroom
foreach ($s in 1,2,3) {
    & $py -I -B -u offgrid.py --seed $s --name "v2offgrid$s"
}
& $py -I -B offgrid_scores.py
foreach ($s in 3,1,2) {
    & $py -I -B -u headroom.py --seed $s --reference "v2offgrid$s" --name "v2headroom$s"
}
```

## Where the count went

[Independent audit](headroom_scores.py) of [828 recorded panels](metrics/headroom_panels.csv) and [totals](metrics/headroom_totals.csv). Reduce each incoming impulse by four and multiply the output coefficients except the intercept by four. This tests the ±1 voltage limit without changing the unsaturated equations. Every unsaturated history also produced exactly the same numerical outputs under the scale change.

On the original third 3.6-second fit, two channels hit a rail, the earliest at 3,060 ms. Timing had already finished. With smaller impulses both counting and displacement recovered from 0/128 to 128/128 and both deadlines were still right on all 128 trials. Removing the additional interval input while leaving the real decay time intact also recovered those two quantities. The latter test changes other outputs and is only diagnostic.

The new five-second set uses 128 pairs over four clocks in each order. All three fits clipped on all 128 regular 10 ms trials. Charges at their original amplitude produced 0 / 1 / 0 correct counts and 0 / 0 / 0 displacements there. The smaller pulses gave 128/128 on both quantities at every speed in both orders. Ordinary pairs within 20 ms were 504 / 504 / 504 of 512. Compensated GRU got 504 / 504 / 503. The charge circuit still scored 274 / 285 / 276 of 512 when cues arrived in reverse order. This confirms the prediction of a fix for saturation, and fails the general timing gate.
