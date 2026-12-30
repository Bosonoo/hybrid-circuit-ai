# FADEWIRE | A sufficient population for a fixed destination preference

Prospective method fixed 30 December 2026 UTC **after** the PINWIRE coefficient results, including the signs and magnitudes of all initial and fitted biases. This is an explanatory bound. No new behavioral gate, fit or claim about the onset of errors. We use the same 30 systems before and after training (6 development, 24 replication). In particular we already know that their 240 enclosed limiting gaps are separated from ±0.000001. This is why it is reasonable to try to make the eventual result quantitative.

## Claim to check

For each order r=1 through 4, consider 2r actual exchanges after a one-token opening. The two destinations D,E start empty. Neither is touched except that D participates in the penultimate exchange and E in the last. The other participants are arbitrary. The sites and the public filter start at zero. All events including opening have three lit samples then one blank, as in [PINWIRE](PINWIRE.md). All systems, counts and timings are fixed. Interpret trained and initial binary32 weights as exact real constants and evaluate the same real sigmoid and tanh updates with public filter (h+9m)/10.

A sufficient bound n≥N would ensure that the final logit difference D minus E exceeds the tolerance in absolute value with the sign of the limiting bias for *every* history of this form. It implies exactly half of the destination comparisons lost on the alternating lanes, even at the positive tolerance. No statement of exact full winner, exact size of first loss or monotonicity of learned performance follows. The bound is allowed to be far larger than the tested populations.

## Procedure

Keep three intervals for an inactive site, D and E, plus the public register. At the input to each tick at most k distinct sites could have been activated. Initially k=0. After a first lit sample of each event add one for opening or two for a trade. Repeats and blanks add zero. The other n−k sites have the same unmarked activity u. No site ever leaves [0,1], since a cell update is a convex combination of levels in that interval. Thus for n≥N≥k and a ≤ u ≤ b, its population mean m satisfies

    (1−k/N)a ≤ m ≤ b+(1−b)k/N.

If k is only an upper bound this remains true. When k exceeds N, cap k/N at one to retain the vacuous mean bound [0,1]. First form m. Then use the old register and this mean in all three site steps, advance the public filter, and charge newly touched sites. The bound holds even if the assignments of the k activities in [0,1] vary independently at each time. It therefore ignores information. One may take N real or infinity in the mean bound. At infinity the result encloses the earlier B_r. The three copies are test particles, with effects on the public reading bounded in the measurement rather than fed back individually.

Use the [outward integer operations](masswire_bound.py) at 160 fractional bits. Search N=2^e, e=4,...,128. Require the upper bound on 1/n at N, verify both the first successful exponent and its predecessor when in range, and retain failures at the ceiling. Nested enclosures justify binary search. Check both traversal orders. Recompute incoming means from exact fractions in tests. Compare signs with the previously checked zero-frequency enclosures and all covered finite reference scores. Keep all 240 reported rows. Count sufficient exponents only, including the lower and upper search boundaries and distinguish unresolved ones. This is a computational corollary, not a held experiment. A formal proof checker of the underlying runtime is not supplied.

Use at most one hour per traversal and group, 16 MiB new tables, with the same 17 GiB minimum storage reserve. Local CPU, no paid computation, no new data or devices.

## Verified thresholds

30 December 2026 UTC. [Development](metrics/pairwire_fade_dev_summary_001.csv) resolved 48 of 48 and [replication](metrics/pairwire_fade_rep_summary_001.csv) resolved 192 of 192, counting the two learning stages, orders and learners. The respective exponent ranges were 9–33 and 8–26, with 8–23 on the 24 fitted replication networks. The zero-frequency check always agreed and so did all finite reference decisions covered by the thresholds, 20 and 204. The calculation gives a sufficient bound. A decision can settle much earlier or cross the tolerance several times before settling.

The bound uses [integer interval operations](fadewire_bound.py). [Driver](fadewire.py), [regrade](fadewire_grade.py), [tests](test_fadewire.py). With the same WORK and group as PINWIRE run

```
python -I -B fadewire.py WORK rep
python -I -B fadewire.py WORK rep --reverse
python -I -B fadewire_grade.py rep
python -I -B test_fadewire.py
```

Replace rep with dev for the original six. Both directions reproduced the exact integer rows. Times were 48.819 and 54.323 s for dev, 176.163 and 197.584 s for rep. Six unit tests and the two public regrades passed. No new fitting, cloud charges or devices.
