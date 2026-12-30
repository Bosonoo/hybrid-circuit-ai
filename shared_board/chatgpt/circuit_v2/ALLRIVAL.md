# ALLRIVAL | When every interfering word changes every symbol

Method fixed 2026-12-30 UTC after [GAPCURVE](GAPCURVE.md), on previously studied dictionaries. This is a new mathematical comparison. The question arose in interpreting the single-position ceiling. No new neural training, no new data, no claims about a learned decoder.

## What is held fixed?

Use (A) a word set W of K distinct incoming words each changing all L positions of the target, so all harm vectors are nonnegative and take one unit per position, (B) n freely variable old rows with normalized categorical probabilities at each position, and (C) a convex combination of rows shared by all L positions. Each write replaces the same fraction of every row. As before, compare the optimal critical fraction of a query chosen after the change with one chosen before it. A tie counts as failure. Require initial margin at least μ>0, allowing equality. Let t and u denote the reciprocals of the adaptive and precommitted prices, respectively. The gain is t/(1+t)−u/(1+u), with μ≤u≤t≤1.

This restriction isolates whether dependence across positions alone can make waiting valuable. It removes all negative components of the harm and relaxes the old-source restriction. Keep distinct the maximum over this class, the maximum for one of its particular dictionaries, and a trained bank.

## Analytic predictions before the new checks

For L≥4 let S=min(n,L,K). At t≥1/2 predict u≥max(μ,t−(1−t)(1−1/S)). The class maximum should be achieved at

    t = max(1/2, (Sμ+S−1)/(2S−1))

with the lower bound on u tight. For the class statement take K as an **upper** budget, allow at least two rivals per position and take S≥2. The upper bound also holds on a specific dictionary of size K. S=1 gives zero. Without a bound on K or L the supremum at arbitrarily small positive margins should be 1/3. The binary all-change dictionary is trivial.

The case L=2 with three rows may be special. Predict the exact lower boundary at t in [1/3,1/2] to be max(μ,t²) if three rivals per letter are allowed and the vocabulary budget is unrestricted. For small μ the optimizer should be the small positive solution of t+1/t=1+√5, with gain about 0.150142. Other short-length cases will be studied with analytic bounds and constructions. Use no observed outcomes to adjust these predictions.

## A test on all earlier word sets

Take the 144 [WORDCOVER](WORDCOVER.md) dictionaries and remove every incoming word that matches the target anywhere through its stop. Count words after deduplication as in that study. From its public table we already know lengths, counts of such words (0 through 6) and that six sets are empty. No new packing test has yet been run. Keep all inputs in the table, flag the six empty sets as outside the claim, and evaluate all 138 remaining. Retain n=32, freely variable categorical rows and μ=1/16, below the proposed optimum's initial margin in every case.

For each nonempty set look for S position–rival pairs at distinct positions such that each is hit by some word and no word hits two. This only uses symbol coincidences internal to the given dictionary. When such a collection exists, try a bank with a separate covering column for each word. At t=1/2, at each chosen position use target mass 1/2 and put the remainder on the chosen rival if the word misses it, or on a different rival otherwise. Keep all unchosen positions safe. Check both prices and the initial margin by exact primal and dual arithmetic. Compare to the formula. This is a sufficient test. On a miss report the best size found and lower and upper bounds. Do not count an empty dictionary or zero price as a positive gain.

Predict the size test and matching construction certify the proposed maximum on **at least 100 of 138** sets, with no overshoot on any verified bank. Record singleton cases separately and disclose the prior inspection of WORDCOVER counts. Require an identical reversed-order replay on public files. This is a comparison of optimal constructed rows on a restricted dictionary, not an estimate of performance.

## Independent checks and limits

Exercise one-letter and binary controls. Verify the claims on explicit banks for multiple row and position counts. Include all 511 nonempty subsets of the 3×3 two-position all-change dictionary, using exact arithmetic at sampled rational requirements. Test the small special case beyond merely evaluating one maximizing example. Include demand for a positive floor. Allow at most two local CPU hours for the new experiments and at most 100 MiB of new files. No training, private or sealed items, rentals, or changes to previous outcomes. Stop and report any failed inequality before proceeding.

### Initial construction failure and correction, before a complete table

The first traversal stopped on zero-based case 5 (account 1, role 2) with two words, five positions and two marks. The implementation put the residual on a single rival even at an unmarked position. In position 3, rival 1 then tied the target in every row. The bank failed the stipulated **initial** margin. No file of measurements had been written. The marks were (0,5) and (1,5). The failing construction is retained as a regression check.

Keep all earlier inputs and gates. At every unmarked position make all comparisons equal to t by assigning target mass t and sharing the residual uniformly over all letters including the target. Keep the earlier rule on marked positions for at least two marks. For a single mark use the same uniform allocation at all positions, because the intended gain and the upper bound for a singleton are zero. Report singleton controls separately. Recheck both the initial and protected margins from the probabilities.

## Results

[Analytical proof](ALLRIVAL_PROOF.md) · [Construction](allrival.py) · [Study](allrival_study.py) · [Finite comparison](allrival_limits.py) · [Tests](test_allrival.py)

After the implementation correction, all **138 of 138** nonempty restricted dictionaries matched the maximum for their size and length. This clears 100. Fifteen singleton controls had zero gain. Every one of the 123 others had a positive maximum. Of those, 39 had certified difference 2/15, 32 had 4/21, 46 had 2/9 and six had 8/33. The six empty sets are outside the optimization. [All 144](metrics/allrival_packing_001.csv) are reported in order. Codes p0r1.1r4 select rival 1 at position 0 and rival 4 at position 1. The new measurements are calculations on public letter codes. Neither the maximizing memory nor the read weights are learned.

The small [finite comparison](metrics/allrival_limits_001.csv) checked 511 dictionaries at ten rational levels and row budgets 1, 2, 3, 4 and 9. For each dictionary order its observed rivals in all possible ways within each position. At fixed t, assign the shortfall budget at a position to the largest permissible projection weights first, skipping the incoming rival. This minimizes all ordered prefix projections simultaneously. Under each ordering let the examiner optimize weights as convex combinations of uniform prefixes, with total support restricted to the smaller of the row count and dictionary size. Solve the resulting finite game. An optimal static multiplier induces one such projection, so this procedure gives a **lower** bound on u. It need not realize the projected optimum on a bank of that row count.

All 25,550 bounds passed the interval-specific tests. Where a positive floor applied, extra comparisons at 1/25, 4/25, 1/4 and 1/2 also passed. The sampled near-peak point 173/500 is only a finite comparison. The analytical argument locates the three-row optimum at about 0.3460143392, giving a maximum difference of about 0.1501415530 at small floors. The script hashes the ordered 511 rational bounds for every level and row budget. Reuse across orderings and repeated constraints reduces the number of distinct games to 5,360.

### Replay

```text
python -I -B test_allrival.py
python -I -B allrival_study.py
python -I -B allrival_study.py --reverse
python -I -B allrival_limits.py
python -I -B allrival_limits.py --reverse
```

All eight controls passed. On the local CPU the corrected packing checks took 9.927 and 9.960 seconds. The two dictionary sweeps took 5.640 and 5.687 seconds. The three tables were identical between orders. These times include other running work and no paid computation.
