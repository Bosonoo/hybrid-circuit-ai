# GAPWIRE | Numerical verification of two timing experiments

Supplement to [MIDWIRE](MIDWIRE.md) and [WEIGHWIRE](WEIGHWIRE.md). Keep both score rules, tie conventions, all timing controls and all fits. This is an independent implementation of the arithmetic after fitting, not a fresh empirical hypothesis. The previous fits have already been scored. I checked the first previous Slots fit on this method while the new WEIGHWIRE repeats ran. The 72 new fits remain unscored at the time of this specification.

## Scope

For each stored binary32 weight vector interpreted exactly, apply the equations in [MASSWIRE](MASSWIRE.md) over the reals. The hidden update is (h+9m)/10. Certify the actual winning letter of every three-decision record, or a tie for the purpose of the margin test. This is stronger than testing only whether the correct site won. Include all 36 types for each of these programs.

* Every size from 6 to 24 on each of 24 previous fits and 72 new ones.
* Every single tick switch and its complementary switch at the selected size and twelve. For the new fits also include fourteen. As in the empirical data, use the union of the requested sizes. In this audit a coincident size does not require a duplicate proof.
* For the 72 new fits also include all nine levels of the tick-five change at these same sizes, plus the two component-only changes. Keep both levels 0 and 8 as checks of alternate implementations of the endpoints.

The 96-date long panel remains a separate replay in its original arithmetic. This supplement does not claim to enclose it. It does not classify populations beyond the prescribed tests. See [TIDEWAY](TIDEWAY.md) for the different unmodified integer-size verification on the earlier fits. No proof here concerns arbitrary device implementations of floating-point arithmetic.

## Outward rounding

The calculator retains a state interval on the grid S=2^160. Gates and levels reuse the exact linear maps and directed blend from masswire_bound.py. The input signals are zeros or ones, so their contribution to the affine bias is exact. Five distinguished sites are allowed, including any with no marks. Keep one background state for the rest. At the mixed tick, for strengths i/8, j/8 on the opening site and four other distinguished sites respectively, let

    a = 48+(n-6)i
    b = 48+(n-6)j
    d = 48n.

The six weights are (a,b,b,b,b,d-a-4b)/d. They are nonnegative for the specified sizes and levels, so use all lower endpoints to minimize and all upper endpoints to maximize. At other ticks the denominator is the applicable n or 6, with weights 1 for each distinguished site before normalization. An extra indistinguishable site is included in comparisons at n>6. Using 6 as the denominator does not remove any actual competitors.

## Independent logistic bound

Let P=2^192. For each r from 0 to 20 set z=256^(-r). Bound exp(-z) from below by the alternating Taylor sum through degree 55, then round down on the P grid. The error is less than 2/P since P/56! < 1. Build each row of 256 powers starting at one and multiplying repeatedly by this lower bound with downward rounding. The inputs at every multiplication are in [0,1], so each power's error is at most 3k/P after k multiplications, k<=255.

Take the middle grid point of an activation interval, rounding down. For its absolute value below 160, write the scaled integer as 21 octets with the first octet giving the whole part. Multiply the 21 corresponding entries with downward rounding after each multiplication. The result L is a lower bound for exp(-|v|), with error at most 21*766/P < 1/S. The function 1/(1+x) on [0,1] has derivative bounded in magnitude by one. Substituting L gives an upper approximation whose error is less than 1/S. Rounding it down on the S grid thus has absolute error at most 1/S. For |v| at least 160 the distance to saturation is less than 1/S by e>2. Negative arguments follow by reflection.

Add the grid error and one quarter of the largest midpoint-to-endpoint distance on both sides. This encloses the full sigmoid by the derivative bound. Intersect with [0,1]. Use tanh(v)=2 sigmoid(2v)-1. All steps after weight extraction use integers, except exact rational arithmetic building the table. The separate checks of its 5,376 entries, using 115-digit decimal approximations, are tests rather than the proof.

## Winner and tolerance

Site i has gap 12 times its own level minus 12 times the greatest competing level. A lower gap above 0.000001 proves the unique reported winner. If every upper gap is at most 0.000001 the test reports x, including an exact equality. Otherwise retain u for an unresolved comparison. No unknown or disagreement is acceptable. Each output row has 108 characters in history-major order and the following bounds.

* slack is a lower bound in 10^-15 score units, rounded down, on distance of the largest winner gap from the threshold across all 108 decisions. Use the lower gap of a winner on one side, or the largest upper gap on a tie on the other side. An unknown has zero assigned slack.
* spread is an upper bound rounded up in 10^-21 level units on the largest width of an individual site interval at those comparisons.

Reverse the order of independent fits, programs and types. Require sorted records to agree byte for byte in a second process, and reconcile each stored verdict against the earlier forward program with a separate grader. Reversing traversal does not reverse the order of updates in a trajectory. The local audit uses at most four hours per 24-fit block per direction, one CPU thread per job and the existing 17 GiB space floor. No fitting, downloads, physical events, private inputs, rentals or new checkpoints.

## Reproduce

Use only trusted refits made from the archived synthetic course and keep them outside Git. Reproduce the original evaluations first as described in the linked studies. From the project directory run these commands, replacing WORK with that root. The unit tests use no fit. Without --write the two previous commands require the earlier data and completed earlier numerical tables. The rest require the new empirical score tables and their completed numerical tables.

    python -I -B test_gapwire.py
    python -I -B gapwire.py WORK previous
    python -I -B gapwire.py WORK previous --reverse
    python -I -B gapwire.py WORK new --block 1
    python -I -B gapwire.py WORK new --block 1 --reverse
    python -I -B gapwire.py WORK new --block 2
    python -I -B gapwire.py WORK new --block 2 --reverse
    python -I -B gapwire.py WORK new --block 3
    python -I -B gapwire.py WORK new --block 3 --reverse
    python -I -B gapwire_grade.py

The --write switch is for initial creation of absent public tables only.

## Original 24 fits

Both traversals of the earlier cases completed with byte-identical tables. All 171,072 decisions over 1,584 programs agree with the earlier records, with 2,042 ties under the tolerance rule. No unknowns. The smallest lower bound on the distance from the winner threshold was 204,824,372 times 10^-15 score units. Forward through the last fit 211.523 seconds, reverse 202.871 seconds, on the original audit machine. See [programs](metrics/pairwire_gap_early_programs_001.csv) and [summaries](metrics/pairwire_gap_early_summary_001.csv). The earlier grader is available as `python -I -B gapwire_grade.py --earlier`. The 72 new fits stay separate.

## The 72 additional fits

All three blocks completed in both orders. Exact interval checks verified every short-history decision in the 8,823 program rows. There were 952,884 certified decisions across all 72 networks, including 26,622 ties, with zero unresolved decisions and zero disagreements. Every program contains the same 36 types at three decision times. Many different programs, cases and networks reuse material. These are checks of a finite calculation, not independently sampled events.

| Starts | Programs | Ties | Smallest slack bound in units of 10^-15 | Forward s | Reverse s |
|---|---:|---:|---:|---:|---:|
| 201–212 | 2,941 | 5,312 | 3,288,294 | 389.01 | 372.08 |
| 213–224 | 2,906 | 8,632 | 693,414,343 | 387.941 | 369.307 |
| 225–236 | 2,976 | 12,678 | 2,144,294 | 386.296 | 383.781 |

Time through last fit, before the final CSV comparison. The maximum bound on the widths of site-score intervals at comparisons was one unit of 10^-21. See [all aggregates](metrics/pairwire_gap_totals_001.csv) and program files [one](metrics/pairwire_gap_1_programs_001.csv), [two](metrics/pairwire_gap_2_programs_001.csv) and [three](metrics/pairwire_gap_3_programs_001.csv). The static recount checks seals and the verdict assigned at each position against the frozen records. Combining the two cohorts of 96 networks in total gives 1,123,956 decisions per traversal. The article tables and plotted values can be regenerated with `python -I -B wakewire_exhibits.py`. The study leaves the primary WEIGHWIRE outcome negative. Exact real arithmetic for these fixed binary parameters does not predict all single-precision decisions.
