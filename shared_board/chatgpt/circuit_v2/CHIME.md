# Two requested deadlines and a changing clock

In the old MT bench the model learned to name familiar pauses at a single frame rate. [A later check](INTERVAL.md) recovered time across changed frame rates for one starting cue but lost it with another. [BEAT](BEAT.md) asked two questions at once while events happened in the middle. The learned recurrent cells had difficulty with the starts and the later crossings. Here the question is what a passive electrical trace actually retains.

**Scope.** The experiment uses a 24-value state and direct signals. It has no language or desktop input. A good result means there is enough information left in the state for a linear readout trained on these tasks. The main 5M circuit does not receive a stopwatch, an answer, an external counter or any of these measurements.

## One tick

The [bank](chime.py) gets eight input currents. Two announce the start of an interval. Two give its size on that frame. One is a flash, one a signed displacement, one a nuisance signal and one a centred frame duration. No absolute time, cumulative quantity, answer or goal timestamp is present. A seeded orthogonal matrix mixes all eight together, without identifying their roles. Each of the resulting currents enters three capacitors with discharge rates .01, .10 and .40 per second.

With charge gain .01, a channel emits the old voltage times exp(−rate × seconds) plus the new charge, limited to the interval [−1,1]. Thus one flash adds the same charge at either 10 or 25 ms. The voltage loses more during a long intervening frame. There is no reset at the second request. A signed charge may partially cancel an earlier charge. The fixed circuit has 64 mixing coefficients and 24 rate entries. The six outputs use one fitted matrix of 24 × 6 coefficients plus six intercepts. For a crossing the first nonpositive output after the trigger counts. No offset or interpolation is added.

The [controls](fit_chime.py) have the same 24 live values, practice and readout size. Three fixed GRU limits use a constant update bias with zero recurrent contribution to the candidate. Their new signal is tanh of the same scaled projection.

- **Diagonal** retains the same fraction on every tick. It injects the conventional complementary fraction of the new signal.
- **Scaled** raises this retention to the observed frame duration in 20 ms units. This also changes the effect of a single pulse.
- **Compensated** uses the measured retention but the nominal injection. This strong control tests whether the separation between a pulse and elapsed time accounts for the result.
- A **nominal** charge bank ignores duration in the discharge, while a **single** bank uses the middle rate throughout. Both still see the same eight raw inputs.
- Three other controls recover the actual mixed-practice BEAT circuit, ordinary GRU and scaled GRU. They have 2,376 previously trained recurrent coefficients. We verify the model hashes and compare against the original forward pass before refitting their final 150 coefficients. Their earlier optimisation cost is listed separately. The fixed diagonal conditions are restricted cases. None is evidence against more general GRUs.

## Practice and all held cases

Each seed reuses 600 distinct mixed-clock batches of 32 histories × 121 exposures from BEAT. The SHA-256 of all batch digests must match the saved training run. A centred ridge solve, relative penalty 1e−8 after standardisation, uses valid targets only. Teacher signals at each eligible sample give elapsed time, two remaining times, sum, flash count and signed displacement. State dynamics run in single precision. Accumulation and the readout use double precision. This is supervised readout fitting with no extra optimiser updates. All charges start at zero for a new history and evolve continually within it. Timing is process-local CPU time measured by elapsed seconds, including competition with other jobs. Equal exposure and width do not imply equal runtime.

The 72 ordinary histories have unseen pairs of numbers. The same 72 are played with reversed onsets in a separate control. [Another 72](chime_world.py) include one or two values from 10 through 12, making requested delays of 2.0–2.4 s. Practice uses digits 1–9 and 200 ms per unit. The extended set has independent jitter and events. Five schedules per set give 360 trials per fit. They share histories and are not 360 independent cases. On each fit ten more ticks in a second process have to reproduce every state value, output and both deadline signs on 72 extended histories.

## First charged bank results

| Trials per fit | Both within 20 ms /360 | Both exact /360 | Order, ignoring ties | Sum, count and signed travel |
|---|---:|---:|---:|---:|
| Different pairs | 271, 270, 269 | 76, 78, 76 | 340/340 each | 360/360 each |
| Reversed starts | 190, 187, 200 | 60, 45, 49 | 345/345 each | 360/360 each |
| Longer requests | 259, 259, 258 | 60, 59, 57 | 355/355 each | 360/360 each |

The first study failed the joint timing test in every fit. The compensated control got 262, 269 and 261 ordinary pairs within tolerance. The previously learned GRU features gave 14, 26 and 12, and time-aware GRU features gave 21, 14 and 3 with the new readout. The simpler fixed-rate controls also recovered the sum, count and displacement. Do not attribute all of the arithmetic to the mixed leaks. A charged pulse naturally integrates signed distances. This is a test of recovering small integers from analog signals, not symbolic maths.

## One change to the training objective

On fit 1 the mean elapsed-time error was 1.207 ms on the 25 ms schedule, yet only 28/72 histories hit both deadlines within 20 ms. Slightly positive voltage at the right moment can cost an entire frame. The [registered revision](chime_boundary.py) supplies a margin on two observations during practice only. Pick the nearest actual observation to the due time, using the earlier one on a tie, then the preceding sample. A squared hinge asks the first of these chronologically to stay positive and the next to turn negative, with 5 ms of separation from zero on each. Its weight is 9 relative to the ordinary mean squared error for each timer. Exclude timers that do not finish by the end of practice. The solve retains the other four outputs exactly and verifies the original fit before changing the two contact outputs. Time and event flow and the decision at evaluation are unchanged.

[Score per schedule](metrics/chime_panels.csv) · [Scores combined](metrics/chime_summary.csv) · [First missed trials](metrics/chime_errors.csv) · [Training costs and restart checks](metrics/chime_fit.csv) · [Independent recount](chime_scores.py)

## Commands

From the [local setup](COMMANDS.md) after the mixed [BEAT](BEAT.md) runs. Use fresh output names when repeating the experiment.

```powershell
& $py -I -B -m unittest discover -s . -p 'test_*.py' -k test_boundary -k test_chime
foreach ($s in 1,2,3) {
    & $py -I -B -u fit_chime.py --seed $s --name "v2chime$s"
    & $py -I -B -u fit_chime.py --seed $s --previous "v2chime$s" --name "v2chimeagain$s"
    & $py -I -B -u fit_chime.py --seed $s --compare "v2chime$s" --name "v2chimeboundary$s"
    & $py -I -B -u fit_chime.py --seed $s --previous "v2chimeboundary$s" --name "v2chimeagainboundary$s"
}
& $py -I -B chime_scores.py
```

## Results after teaching the crossing

Out of 360 paired trials per order, using the same 72 requests over five clocks. The two controls below both see the measured interval. Nominal also receives it on a sensory wire but always advances its leakage by 20 ms.

| Bank | Ordinary within 20 ms | Both exact | Reversed within 20 ms | Extended within 20 ms |
|---|---|---|---|---|
| Charge | 360 / 360 / 360 | 357 / 359 / 360 | 200 / 210 / 200 | 332 / 338 / 340 |
| Compensated GRU | 360 / 360 / 360 | 357 / 358 / 360 | 200 / 220 / 220 | 331 / 337 / 340 |
| Nominal | 160 / 160 / 154 | 119 / 119 / 116 | 48 / 55 / 68 | 104 / 104 / 100 |

Charge met all five ordinary panels, zero of five reversed on each fit and 3, 4 and 4 extended panels. All ten-step continuations were exact for the nine alternatives and 72 simultaneous histories in each fit. The four non-crossing outcomes remained unchanged. Training on the sampling boundary helped even on the fast clock. My prediction of an exactness cost there was wrong. At 10 ms the original delivered zero of 72 exact pairs on each fit. The revision delivered 69, 71 and 72. Counting time from a cue arriving second is still difficult. All tested clocks in this table include the exact deadline. The [between-frame test](offgrid.py) keeps both sets of fits and all controls unchanged. No result here used a running 5M motor policy.
