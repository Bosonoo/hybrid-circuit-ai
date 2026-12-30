# TIDEWAY • Independent enclosure of a stopped interval comparison

**Status on 30 December 2026 UTC.** The first development walk reached its registered 16,000-probe limit for start 2 tied, type 3, two real uses of the same pair including the initial holder. Of 216 type-by-fit calculations one has unknown leaves. The seven outstanding intervals start at 8,003. The remaining 215 have no unknown leaves. The first evaluation records remain unaltered. Its summary withholds every limit for a learner if any tail remains unclear. Type 3 has just n−1 labelings for a fixed opening holder. Hence even failure to determine that type cannot change the leading normalized limits here.

There is an additional issue with asking for an identical partition from the other direction. The walk is depth first and charged as it goes. When a probe ceiling cuts a walk short, reversing its order can leave a *different* part of the domain unvisited. All completed classifications should agree on their intersection. We will keep both censored walks, test that property exactly, and test byte equality of every complete comparison. The alternate walk will use the same probe limit. Reversal equality of two partially censored partitions is not a claim of this amendment. The gate and sample do not change.

## Supplementary plan

Before seeing the 24 new width certificates we fix a separate supplementary calculation. Use it for any type and model where a walk stops early. Recompute the entire domain for this type using a centered form with a common variable x=1/n. Check every implication of each original traversal. Require two identical supplementary tables in opposite order. No substituting a successful extension into the original counts. Charge at most 16,000 evaluations per affected case and direction, one worker, an hour per direction for the additional calculation and at most 128 MiB of TIDEWAY tables, retaining the 17 GiB minimum. No model changes, devices, networks as services or paid computation.

At a trial interval center c keep, for every intermediate scalar f, an interval for f(c), one for its range, and one for the secant (f(x)−f(c))/(x−c). Linear maps push all three through, omitting the bias on the last. For products write the difference as the sum of each change times the other factor's endpoint average. For the sigmoid use its derivative on the input segment. Intersect the direct enclosure with the center plus (x−c) times the slope enclosure. Dependence on the common x can cancel within a linear combination of slopes. All three calculations use integer rounding outwards on the same grid. Overlap with sampled 78-digit real calculations is an error check. It does not prove a sign.

The separate verifier will preserve uncertainty wherever the budget or these methods do not decide a comparison. It will reject even a single incompatible classification. The input order, count formula, thresholds and reference cases remain fixed. We will report the first negative result even if this method closes all the remaining intervals.

## Traversal log

30 December 2026 UTC. The unmodified development traversal in increasing order finished 30,711 probes on 216 histories by model, keeping 15,467 leaves at 2,131.67 s. The decreasing traversal of the unmodified code had 15,471 leaves at its last model progress record (2,363.163 s) and failed its exact table comparison on the first shard. The discrepancy is retained. We do not certify the first protocol as reproducible in both orders. The four additional leaves were all reported in the seed 2 Tied block by the model progress counts. The source below checks at the level of the individual leaves.

* [Mirror](tideway_mirror.py) uses the original method with reversed traversal. It verifies every complete case and saves every censored case in full.
* [Secant enclosure](tideway_slope.py) preserves common changes in 1/n and requires the saved signs to agree wherever determined.
* [Join and report](tideway_cover.py) checks domains and creates a separate supplementary table. [Tests](test_tideway_slope.py) include incompatible observations and positive and negative secant factors.

The first centered forward walk decided the previously censored case on 3,589 leaves using 7,177 probes. Neither this walk nor a single-order mirror is sufficient on its own. Both checks and the reverse centered pass remain required before accepting it.

## Two completed checks, separately recorded

30 December UTC. The mirror under the original ceiling agreed on the 215 complete cases. For Tied 2 type 3 it left 15 unknown leaves from 6 through 14,583 inclusive, with 8,008 leaves in total on 16,000 probes. This 2,317.131 s run kept the reverse results even though the original byte-comparison assertion failed. The two partial covers leave a joint gap from 8,003 through 14,583. Neither run decides any width inside this gap.

The centered calculation repeated with byte-identical tables, 7,177 probes and 3,589 leaves, zero unknown, 1,275.871 and 1,267.690 s. The join agreed with every determined answer of each earlier traversal on their respective domains. Type 3 has truth A, B, A. The three correctness bits are 110 at six sites, 100 at seven and eight, and 101 at every size from nine onward. A zero reports failure of the strict criterion, including a draw. The [supplementary result](metrics/pairwire_tide_dev_additional_001.csv) for Tied 2 is a limiting probability of one for ordinary histories but zero given a move. The first unconditioned error term is 2/n. Keep this separate from the −1 placeholders in the original summary. No change to the principal replication criterion.

From the archive directory after reconstructing the six models in WORK, run the following. The corresponding replication mirror has no stopped cases and needs no slope rows. The programs verify the existing files without --write.

```
python -I -B tideway.py WORK dev
python -I -B tideway_mirror.py WORK dev
python -I -B tideway_slope.py WORK dev
python -I -B tideway_slope.py WORK dev --reverse
python -I -B tideway_cover.py dev
python -I -B test_tideway_slope.py
```
