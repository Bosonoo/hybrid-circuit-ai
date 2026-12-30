# HEAVYROWS | When do several excluded outputs imply several writes?

2026-12-30 04:55:48 UTC. Extension after the six [ROWLOAD](ROWLOAD.md) and nine [archived](READCONE.md) results, before computing the new bound or running any sparse intervention. Existing outcomes are known and stand. An analytical validation. No new training, models, downloaded material or desktop input.

## Claim to test

Retain the ROWLOAD mass and overlap bounds and the same strict loss endpoints and allowances. An alternative lower bound comes from normalising each old witness on the set H with replacement greater than a specified fraction. If its old margin is m, its mass on H is at least L > 0 and row differences have magnitude at most G, its restricted margin is at least G + (m − G)/L. For two distinct targets, the positive part of the sum of these restricted margins divided by 2G is a lower bound on their restricted total variation distance. Thus two witnesses forced apart require at least two heavy rows even when the original sum-of-masses test is inconclusive. On a support of size two all distributions lie on one unit interval. No traversal of three points in their actual order can need length greater than one. If every order has a larger sum of adjacent lower distances, at least three heavy rows are necessary. Only use targets with positive L. Take the stronger of these and the earlier certificates, with exact rational comparisons, never rounding a tie into a strict inequality.

* Report transitions at 0, 25, 50 and 75 percent, separated by family, start and historical versus open training. Primary 25 percent. Predict at least 29 of the 576 open histories (5 percent) at this cutoff improve by one or more certified rows. Quantify the change to the at-least-two count separately. No certificate may exceed the observed count where available. A limited lift leaves the earlier version in the record.
* Stress explicit one-, two- and three-row boundary constructions including identical rows, and random small synthetic banks with known writes and feasible primal and dual witnesses. A false bound blocks the mathematical claim. Every bound is conditional on the same shared bank and update class. No claim of erasing information from the entire network.

## Sparse local interventions

Six public reader fits, unchanged. Use both histories of pairs 0, 6, 12, 18, 24, 30, 36 and 42 among 48. Compare subsets of the same distracted update, sizes 0, 1, 2, 3, 4, 8, 16 and 32. In one order choose a random permutation via Python Random(801191 + 2 × pair + side). In another, rank rows by the product of actual replacement times the largest clean question query weight for any of the three words (decreasing, ties by index). This second order is an examiner with access to branches and has no role in any ordinary answer. Both orders start from the identical old bank. Inactive rows retain the original contents exactly. Compute actual numbers above each cutoff and both lower bounds, exact word loss, near ties, and agreement at both common endpoints. Recompute in reverse traversal in a fresh process. Publish margins, case indices, mask identifiers, row counts, proof fingerprints and standalone recount. Keep the weights local.

* Predict more strict losses at four rows in the ranked condition than random in at least five of the six fits. Report orientation, all budgets and ties. Report overestimation counts separately for actual counts 0, 1, 2 and at least 3. An empirical sensitivity comparison cannot prove a theorem. Selectivity of the ordering combines write size and examiner query weight, so any advantage does not isolate one cause.
* One local evaluation thread, ≤45 elapsed minutes in aggregate, 150 MiB additional local files, 17 GiB free-space floor, zero incremental spend. Skip rather than loosen verification after an interruption and preserve failures.

## Results

The 25% lower count [increased](metrics/heavyrows_main_001.csv) for 66 of 576 reader histories (2 from one to two, 64 from two to three) and 94 of 864 historical histories (1 and 93). The prediction of at least 29 on the open fits held. 356 of 576 open histories now require at least two affected rows. Direct measurement finds all 576. The interval argument adds information without making the count tight. The 600 synthetic constructions and exact boundary examples passed the [proof checks](test_heavyrows.py).

At four permitted rows, 35 versus 3 strict losses across the 288 query instances in each order. Each of the six fits has 16 histories of three. Splitting the aggregate by fit gives [15/0/15 versus 0/0/3](metrics/heavyrows_contrasts_001.csv) on simultaneous fits and 0/2/3 versus 0/0/0 on sequential fits. Four wins and two ties **miss the prediction** of at least five wins. The ranking contains both actual write size and future query information. The 1,536 masks include intentionally repeated initial and final conditions. The 25% cutoff produced [0 overstatements](metrics/heavyrows_accuracy_001.csv) on 235, 221, 244 and 836 histories with 0, 1, 2 or ≥3 rows over the cutoff. Exact counts in 235, 24, 0 and 0 respectively. Runs with three possible losses can never certify more than three rows. All fits matched in a [fresh reversed examination](metrics/heavyrows_replay_001.csv). Total measurement time inside per-fit loops 19.26 seconds, excluding imports, reporting and tests. No extra cost.

## Reproduction

Start in the V2 folder. [Obtain the six readers](PAPER_STUDIES.md#end-to-end-public-reader-training) first for a full replay, using the same WORK and environment. The first three commands need only the public results, Python and NumPy. The final command checks the local receipts and the forward and reverse digests against the public record.

```text
python -I -B test_heavyrows.py
python -I -B heavyrows.py
python -I -B heavyrows_sparse.py
python -I -B heavyrows_exam.py WORK
python -I -B heavyrows_exam.py WORK --reverse
python -I -B heavyrows_sparse.py --local WORK
```

Rows of [the sparse record](metrics/heavyrows_sparse_001.csv) contain three margin enclosures in integer units of 1e−8, plus signature digests of witness vectors. The mask starts with m, followed by y or n for rows 0 through 31. Reconstruct all four limits from the unchanged old endpoints and the new upper endpoints. The [panel sums](metrics/heavyrows_overview_001.csv) distinguish exact counts, old and restricted lower bounds, lost answers, ambiguous new endpoints and measured counts. All 16 histories for each mode and seed use the very same stimuli. In the public recount, the examiner is absent.
