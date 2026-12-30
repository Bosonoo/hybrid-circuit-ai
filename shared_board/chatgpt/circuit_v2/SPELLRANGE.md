# SPELLRANGE | Over every dictionary at the trained bank

2026-12-30 05:46:17 UTC. A secondary study. [COATTAIN](COATTAIN.md) and [WORDCOVER](WORDCOVER.md) outcomes are known. Freeze this plan before computing the new extrema. Keep each of the 1,691 old positive-margin probes, the six reconstructed readers and 37 exclusions. No relearning. The original archive uses just four interruption frames associated deterministically with event wording. The two observed adaptive improvements of at least .01 could be rare because of the words or because of the deposited bank.

## Question

At the original old bank, what is the **largest attainable difference** between the adaptive and precommitted critical uniform replacement fractions? Choose the dictionary separately for each problem. Also maximize the ratio separately. Both are examiner upper bounds. There is no learned or shared policy. The domain consists of all nonempty dictionaries containing at least one word that differs through the required target stop.

* Primary family. All nonempty subsets of all 1–6 letter strings over the 26 lowercase English letters followed by stop, padding any remaining sites by stop. Compare letters only through the target's first stop. This models the glyph path, allowing arbitrary strings unrelated to actual language. Each original dictionary belongs to this family.
* Secondary family. All subsets of the original interruption words for that probe. Drop duplicates after truncating at the target stop. Include the original result as a reference, preserving the original criterion of an absolute fraction gain ≥ .01. This is a uniform-rate comparison only.
* Count strict and material cases by seed and rule, report extrema and how many distinct names have any material case. Compare both families on every row, including ties. Describe counts at ≥.05 and ≥.10. If a majority of probes cannot gain .01 even in the primary family, then changing words alone is provably insufficient to attain .01 on a majority under this protocol. If a majority can, this need not be possible with a single natural dictionary. Neither result is evidence for automatic speech or learning. Counts are descriptive, without independent sampling claims.

## Reduction to test

Let the price of an atom be the maximum of its harm on the old multiplier polytope in equation (6) of the proposed paper, equivalently the atom's contribution to Λ_A in COATTAIN. For a finite list sort by price. Given a dictionary with largest price b, all atoms of price ≤ b may be added without changing its adaptive threshold. They can only decrease its precommitted threshold. Hence complete price prefixes suffice for either extremum. The optimal F witness lets us keep only one attaining atom per active constraint, so no more words than old rows are necessary.

For the primary family compute only one minimal-harm spelling for each attainable positive rival. For a non-stop rival at a letter site replace that letter alone. For a premature stop keep the target up to that site then stop, excluding a stop at site zero. For a rival letter at the target stop append that letter when length allows. The resulting harm is componentwise no larger than any word attaining the given positive coordinate. Replacing each word by the collection of such witnesses for its positive coordinates leaves the componentwise maxima unchanged. Every changed site has harm one at its changed rival and zero at other rivals. Unchanged sites have harm minus one throughout. The adaptive threshold can only increase. This reduces the search over a power set of hundreds of millions of words to at most one direct program and one prefix program per rival. Degenerate price ties are processed together.

## Verification and limits

Use exact rational input, checked integer primal and dual feasibility and equal objectives for all finite LPs. Compare the reduction to full enumeration on small alphabets with early termination, truncation, and tied or duplicate atoms. Independently verify the selected maxima on their small attaining subsets. Audit forward and reverse order in separate processes and require exact matches before claiming empirical values. Check all earlier results are contained. Account for old rows representing partial probability mass and numerical accumulation. Report computation time, any interrupted attempts and validation failures. One local CPU thread, combined six-hour examination cutoff, up to 250 MiB additional working data, a 17 GiB free-space floor and no additional spending or private inputs. A failure leaves the earlier evidence intact. This protocol is public before the analysis, after the same banks were used in other studies.

## Results and reproduction

The old bank imposes a limit even if the examiner can choose **any** dictionary on a separate basis for each target. On 1,211 of 1,691 probes the best adaptive critical fraction is identical to the best precommitted critical fraction at **every** admissible dictionary for that probe. In other words, the maximum of their within-dictionary difference is exactly zero. The maximum is strictly positive on 480 probes and at least .01 on 223. The latter cover 79 of 144 distinct names. Changing the dictionary cannot yield a .01 increase on a majority of these probes. The same conclusion holds separately on all six fits. This concerns worst-content, uniform compulsory rates and optimal convex queries. It says nothing about whether a learned query can improve its actual decision.

| Rule and start | Eligible | Assigned ≥.01 | Best subset ≥.01 | Best over all strings >0 | ≥.01 | ≥.05 | ≥.10 | Largest difference | Largest ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Simultaneous 1 | 288 | 0 | 0 | 56 | 46 | 3 | 0 | .06342 | 1.15244 |
| Simultaneous 2 | 251 | 2 | 6 | 78 | 51 | 22 | 21 | .23455 | 2.89197 |
| Simultaneous 3 | 288 | 0 | 0 | 76 | 31 | 2 | 0 | .05960 | 1.13789 |
| Sequential 1 | 288 | 0 | 0 | 81 | 31 | 4 | 2 | .12914 | 1.87470 |
| Sequential 2 | 288 | 0 | 0 | 102 | 37 | 0 | 0 | .04810 | 1.12374 |
| Sequential 3 | 288 | 0 | 0 | 87 | 27 | 1 | 0 | .06134 | 1.14635 |
| **Total or maximum** | **1,691** | **2** | **6** | **480** | **223** | **32** | **23** | **.23455** | **2.89197** |

The [summary](metrics/spellrange_summary_001.csv) also records 141 beneficial subsets covering 46 names in the original interruption dictionaries. Six material cases there cover three names. With the entire spelling universe, the largest difference is on simultaneous fit 2, pair 29, side 0, role 0. The largest ratio occurs in that fit at pair 45, side 0, role 1. The difference-maximizing set fell strictly short of the best ratio on 14 probes. The sparse constructions used two words in 475 of 480 positive cases and three in the other five. This is not a claim of minimality.

### Why the reductions hold

The multiplier polytope of [COATTAIN](COATTAIN.md) has nonnegative variables. Enlarging an eligible dictionary up to the largest price already present preserves its adaptive radius. It can only increase the objective for the precommitted read, decreasing its radius. Thus one of the complete price prefixes attains each maximum. Keeping one word attaining each active coordinate of a vertex optimizer for that prefix preserves its precommitted objective in both directions. The adaptive objective cannot increase on removal. Consequently this smaller family still attains the maximum. It remains eligible because the precommitted objective is positive.

Given any word with a positive coordinate, at the corresponding site the designated spelling in the plan has the same signed harms. At all other sites it matches the target, except in the case of a premature stop, which also forces the same suffix of stops on the original word. Therefore the designated spelling is componentwise no more harmful. In replacing every available word by the designated spellings for its positive coordinates, every formerly possible mismatch remains possible. At sites with a mismatch this determines all the maxima, including zero for unobserved rivals. Unchanged sites always have harm −1. Hence the precommitted objective stays exactly the same and the adaptive objective can only decrease. Conversely every reduced dictionary is a legal dictionary. Both extrema coincide with those of the full universe. Only 103, 129 and 155 candidates are needed for target lengths three, four and five, respectively, despite 321,272,406 possible strings. The maximum over dictionaries differs from the value on one dictionary containing every string.

### Evidence

The [six tests](test_spellrange.py) passed, including 72 tiny complete powerset comparisons, 14,280 string-pair dominance tests and explicit degeneracies. Per traversal 288,853 cached or fresh program requests had their full unreduced integer witnesses checked. Caching reduced this to 117,289 distinct program solves across probe-specific caches, plus separate uncompressed verification on the returned small sets. The largest pivot count recorded by those caches was 21. Two slot sums on one shared old bank slightly exceeded one, by ≤5 × 10⁻⁹, appearing on three role branches. Exact signed input was retained. For all other measured old slots any missing mass can be distributed uniformly without changing score differences.

[Independent reverse receipts](metrics/spellrange_replay_001.csv) agreed throughout. Summed time inside the 12 per-fit loops was 661.57 seconds. No new fit, charge or external data. To reconstruct start with [these same six readers and their exams](PAPER_STUDIES.md#end-to-end-public-reader-training). The first two commands require only the public material.

```text
python -I -B test_spellrange.py
python -I -B spellrange_grade.py
python -I -B spellrange_exam.py WORK
python -I -B spellrange_exam.py WORK --reverse
python -I -B spellrange_grade.py --local WORK
```

The six trial files are in order of start, simultaneous then sequential at each start. In the [first](metrics/spellrange_trials_001.csv) and subsequent files, od, oq, pd and pq mean observed subset difference, observed subset quotient, possible dictionary difference and possible dictionary quotient. The suffixes f and a give exact critical fractions at that maximum. Keep these as text. The size is the size of the optimal prefix before compression. After the letter i, dot-separated zero-based IDs select the compressed witness in lexicographically sorted unique signed harms, excluding all-match words. Generate these with [spellrange.py](spellrange.py). The witness digest covers every restored LP certificate used in the search. The timing file is not used as an equality gate.
