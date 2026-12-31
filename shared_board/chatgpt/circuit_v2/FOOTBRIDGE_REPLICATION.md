# FOOTBRIDGE | Replication stopped at calibration

**31 December 2026 UTC.** The [initial result](FOOTBRIDGE.md) stands for the first writer only. The three calibrated versions could be built on one of three starts. [BRIDGECODE](BRIDGECODE.md) required all nine before testing a deliberately rotated code. That experiment is blocked by its original protocol. No new alphabet sweeps under this calibration ran. The independent [INKRELAY](INKRELAY.md) measurements on all six unmodified endpoints are unaffected.

## What failed

All six new fits were attempted in the prescribed order of controls per seed. Both full originals were identified and checked against their replays. No weights or test answers were saved for any of these six attempts. The formal comparison cannot count unbuilt fits as measured zeroes, omit them or use a different solver.

* [Start 2](metrics/footbridge_status_001.csv), Mapped, Rotated and Average stopped at trigger construction in [the unchanged teacher](footbridge_fit.py). Let X be the frozen vocabulary input to the gate and c the contact to be recognized. Each projection targets the worst margin in (X[c] − X[j]) dot w over all j other than c. The final minimum after 2,048 projections was −0.657105. Strict positivity above 0.000000001 was required before normalization. There was no exact input collision. The sampled minimum after 1,024 steps was +0.055400. A separating direction therefore existed. The last-iterate criterion still failed. Selecting an earlier step after observing this trajectory would invalidate the comparison.
* Start 3 stopped for all three modes at the maximum absolute coefficient of 10,000. The positive final gap, 0.076427, permitted normalization. Its single precision trigger bias magnitude 11,731.050781 exceeded the limit. The largest absolute send coefficients were below 870 in all three arms. The fit used a matrix of rank 23 and condition number about 55,881. Neither the condition-number limit nor the send matrix caused this failure.
* The same separate inspection reproduced all three accepted start-1 weight digests. Its minimum at projection 1,024 was negative and its final minimum was positive. Trigger bias 7,044.104492. This same schedule can move toward or away from a separating direction. No conclusion that a different optimizer, larger model, different wording or adjusted numerical threshold would or would not work follows.

## Reproduction

The public scalar check needs Python 3.13, standard library only.

```text
python -I -B footbridge_record.py
```

It verifies all nine rows, parent identities and acceptance checks against all the original public fit records. It cannot reconstruct the reported vocabulary projections from decision symbols. With the original trusted private inputs, follow the existing [deterministic environment](BRIDGECODE_CHECKS.md). Use one local GPU process at a time under the original temperature, disk and time guards. Attempt each combination of S = 2 or 3, A = mapped, rotated or average in its own process so that one failure does not hide the next. For each start the mapped invocation here used all three arms, stopping on the first failure, then the two remaining arms were attempted individually.

```text
python -I -B footbridge.py INPUTS TRIALS S all A
python -I -B footbridge_audit.py INPUTS TRIALS
python -I -B footbridge_record.py --compare
```

The six initial calibrated launches returned nonzero status in the first smoke phase. [The retrospective audit](footbridge_audit.py) retains the original stopping rules. It computes the same trigger quantities to identify which check failed, calls the original implementation for each mode, and saves no weights, raw data or trials. Inspecting the three inputs in both orders with fresh processes returned identical scalar JSON rows. Supply that stdout to the last command over standard input. The original export used --write once to create a new table, then the public checks. The audit took 183.6 seconds. Even charging the entire interval from the first attempt to the end of the inspection gives less than nine minutes of the four-hour cap. No paid compute.
