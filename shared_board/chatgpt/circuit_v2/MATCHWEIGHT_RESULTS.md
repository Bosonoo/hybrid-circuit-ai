# Same reminders, different tests

31 December 2026 UTC · [Design and prior observations](MATCHWEIGHT.md) · [Cohorts and source experiments](PAPER_RECOMBINATION.md)

## The result and its main limitation

Compare the primary state split with each of 43 controls on **the same assignment and the same rectangle**. Across all 18 table and start combinations, every complete control success was also a primary success. In every setting there was a complete primary success shared by no control. Under any common weighting of the finite set of occurrences the primary split therefore ties or beats even an examiner who chooses the best control afresh for every occurrence. A strict gain requires weight on at least one primary-only occurrence.

This conclusion has limited evidence on the control side. With just paired correctness required, the controls collectively solved only 8,811 of 152,079,120 occurrences. The 8,811 collapse to **ten** combinations of four local source edges in six settings. Assignments differing only elsewhere reproduce the same answer. Even one combination accounts for 4,093 successes. In the other 12 settings no control ever solved a complete rectangle. Removing any opportunity to copy leaves only one distinct local control success, repeated 332 times. The comparison therefore provides a check against the choice of weights on these data, with little evidence on what a more competitive method could do.

With just three specified corners required, a control sometimes beats the primary on that triple. This happens in 6 of 18 settings under paired correctness. The effect can be hidden by counting how many corners are correct while ignoring **which** ones. Requiring a rival that equals or beats the target on both intact inputs for each decision of both methods, eliminates the three-corner counterexamples. The test still has 25 distinct local cases in which some control passes a triple.

## What was tested

We used the six existing 23-by-23 linked tables G–L, six practice rectangles per table, three initializations per cohort, two versions of the taught answers, two decay settings and 22 choices for how to split 128 coordinates. Each setting has four 22,144-parameter networks. The primary split takes integrated values from the row source and delayed inputs from the column source, with decay 0.2 during learning. The other 43 conditions include the reverse and the no-decay controls. Each trained pair is used repeatedly. Each version has a different target at each tested cell. They must **both** win by more than the original tolerance of 0.000001. See [the design](FOURCORNERS.md) and the [fresh exposures](FOURCORNERSR_DRAWS.md).

For a fixed assignment, the two rows select two monitoring edges and the two columns select two others. These edges are all distinct since the corners themselves are in practice. Hold the edges fixed for every method. An occurrence counts once for each extension to a perfect matching, rectangle and start. The local calculation gives each extendable tuple unit weight within a rectangle and start. The six assignment counts sum to 8,448,840. The six totals of local tuples, summing over rectangles, add to 11,583. Repeating the former for six rectangles and three starts gives 152,079,120. Repeating the latter for three starts gives 34,749. These counts are a census with extensive reuse of measurements.

The following rules apply to each corner separately. We retain the original requirement of two correct decisions at a corner under every rule.

* **paired** uses just paired correctness.
* **away** also excludes either intact winner being the taught answer, individually in each network.
* **dominated** requires, for each network, a rival at least as high as the taught answer on both intact sources. The rival can differ between networks and corners. This rules out any nondecreasing combination of the two scores applied in the same way to each label, even if the combination is chosen separately for each decision. It is an examiner restriction on an explanation.
* **hard** requires rivals with leads greater than 0.000001 on both sources for the primary condition. A control needs only away. The rule deliberately gives the controls an advantage.

## The finite weighting claim

Fix one occurrence and let P be the four-bit mask of successful primary corners. Let C be the corresponding mask of any one control. A k-element demand is satisfied when all its corners are in a mask. A control-only demand exists if and only if some C has size at least k and contains an element outside P. That element can be included in a k-subset. Conversely any such demand contains at least one missing element. Reverse the test by taking all k-subsets covered by P and subtracting the union of the k-subset families covered by individual controls. Combining the masks first would incorrectly let an examiner assemble a new solution out of different controls.

For each required set of corners let p and q be the two indicators. Here q is the maximum across controls **after** checking each on the whole required set. The weighted difference is the sum of weights times (p−q). With no negative cells it cannot be negative under any common probability law. A single negative cell reverses the comparison under a point mass. This elementary argument handles adaptive selection from a fixed list. The statement need not survive changing the set of controls, giving the methods different reminders, generating new training tables, or evaluating a distance to the answer. In particular the study does not determine how the network would select its own reminders.

## Every setting

Each row gives counts under paired correctness. Main and any control denote **complete** rectangles. The two loss columns refer to a specified triple covered by an alternative and missed by the primary in at least one case on that occurrence. Complete control-only losses were zero throughout. The last four columns collapse extensions outside the four selected reminders.

| Panel | Occurrences | Main | Any control | Triple losses | Local | Main local | Any local | Local triple losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 32137512 | 21442877 | 0 | 6819 | 3133 | 2243 | 0 | 3 |
| G2 | 32137512 | 21155535 | 0 | 0 | 3133 | 2228 | 0 | 0 |
| G3 | 32137512 | 13261546 | 0 | 0 | 3133 | 1092 | 0 | 0 |
| H1 | 3370170 | 3134702 | 0 | 169 | 2770 | 2558 | 0 | 1 |
| H2 | 3370170 | 2487127 | 102 | 138 | 2770 | 2292 | 1 | 1 |
| H3 | 3370170 | 2002929 | 0 | 1518 | 2770 | 1878 | 0 | 11 |
| I1 | 4604112 | 3359635 | 0 | 0 | 1527 | 994 | 0 | 0 |
| I2 | 4604112 | 2681717 | 0 | 0 | 1527 | 670 | 0 | 0 |
| I3 | 4604112 | 3206361 | 628 | 0 | 1527 | 869 | 1 | 0 |
| J1 | 4103064 | 2700521 | 1782 | 0 | 2316 | 2035 | 4 | 0 |
| J2 | 4103064 | 2776006 | 332 | 0 | 2316 | 1695 | 1 | 0 |
| J3 | 4103064 | 2181124 | 4093 | 10340 | 2316 | 1000 | 1 | 9 |
| K1 | 2305080 | 1825072 | 0 | 0 | 723 | 662 | 0 | 0 |
| K2 | 2305080 | 1264548 | 1874 | 0 | 723 | 447 | 2 | 0 |
| K3 | 2305080 | 1372229 | 0 | 2674 | 723 | 487 | 0 | 2 |
| L1 | 4173102 | 2306156 | 0 | 0 | 1114 | 699 | 0 | 0 |
| L2 | 4173102 | 2247102 | 0 | 0 | 1114 | 461 | 0 | 0 |
| L3 | 4173102 | 3186081 | 0 | 0 | 1114 | 748 | 0 | 0 |

For example, the first three J rows use the same 683,844 assignments. The table and start codes, preserved from the underlying studies, are in the [main record](metrics/factortable_matchweight_summary_001.csv).

## All four comparisons

Main and other count occurrences with at least one k-subset solved. Gain and loss count occurrences with some primary-only or control-only k-subset respectively. Both can occur on different subsets in the same occurrence. A single occurrence is counted only once in each column. Panels gives the number of settings with a loss. Local losses count distinct local tuples with a loss. The number of affected settings is unchanged by collapsing multiple extensions.

| Rule | k | Main | Other | Gain | Loss | Both | Panels | Local losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| paired | 1 | 152079120 | 136150460 | 140397813 | 20474394 | 17924209 | 18 | 4174 |
| paired | 2 | 151378930 | 22852247 | 151210242 | 2362457 | 2328629 | 17 | 527 |
| paired | 3 | 137166549 | 1001435 | 137094112 | 21658 | 12981 | 6 | 27 |
| paired | 4 | 92591268 | 8811 | 92582457 | 0 | 0 | 0 | 0 |
| away | 1 | 149771948 | 109155109 | 128132646 | 24550408 | 18009362 | 18 | 5766 |
| away | 2 | 126484115 | 6334041 | 125563588 | 628496 | 502991 | 17 | 232 |
| away | 3 | 69535809 | 268459 | 69470001 | 1738 | 968 | 4 | 7 |
| away | 4 | 18284046 | 332 | 18283714 | 0 | 0 | 0 | 0 |
| dominated | 1 | 142717911 | 90020299 | 117666813 | 23457119 | 16147239 | 18 | 5187 |
| dominated | 2 | 96621571 | 2536295 | 96056789 | 335565 | 145761 | 14 | 115 |
| dominated | 3 | 37711028 | 34731 | 37686653 | 0 | 0 | 0 | 0 |
| dominated | 4 | 5997757 | 332 | 5997425 | 0 | 0 | 0 | 0 |
| hard | 1 | 142717911 | 109155109 | 115316837 | 54339177 | 37132809 | 18 | 12620 |
| hard | 2 | 96621571 | 6334041 | 96055417 | 4292022 | 2777420 | 18 | 1117 |
| hard | 3 | 37711028 | 268459 | 37686653 | 233905 | 111768 | 15 | 68 |
| hard | 4 | 5997757 | 332 | 5997425 | 0 | 0 | 0 | 0 |

At three corners with paired correctness, 12,981 of 21,658 contrary occurrences also contain a primary-only triple. On the remaining 8,677 there is no converse win. Different triples can be covered by different controls. The stronger comparison of a strict rival requirement for the primary against away for the alternatives has losses in 15 of 18 settings at three corners. The full result should not be extended to all parts of a response.

## Inspect a counterexample

Take J3, block 4 using zero-based coordinates and monitoring indices. The selected row sources are 54 and 32. The column sources are 2 and 87. This choice extends to exactly 122 matchings. The control uses the reversed outer split at the same decay. Each entry is the ordered pair of labels returned by Left and Right.

| Location | Taught | Primary | Control |
| --- | --- | --- | --- |
| (6, 13) | (20, 16) | (20, 16) | (20, 14) |
| (6, 22) | (16, 20) | (16, 3) | (16, 20) |
| (10, 13) | (16, 20) | (16, 20) | (16, 20) |
| (10, 22) | (20, 16) | (20, 16) | (20, 16) |

The upper-right and both lower corners form a triple won by the control. Changing the upper-right demand to the upper-left corner reverses the outcome. Neither method solved all four. [Run the example](matchweight_example.py) to verify the labels and one full extension.

## How to reproduce

From this directory, with CPython 3.13.14, assertions enabled and no third-party libraries, run the following.

~~~text
python -I -B -S test_matchweight.py
python -I -B -S matchweight_tables.py
python -I -B -S matchweight_example.py
python -I -B -S matchweight.py
python -I -B -S matchweight.py --reverse
python -I -B -S check_matchweight.py
~~~

[The primary calculation](matchweight.py) takes the 115-by-115 outputs and the original binary32 logits. It decodes each finite score to an integer in units of 2 to the power −149. [The matching count](matchweight_count.py) fixes two column sources and deletes the corresponding rows and columns. For each legal pair of row sources, the number of extensions is the permanent of the remaining 19-by-19 incidence matrix. The recursion on remaining columns shares work between choices of the row sources. Reversing transposes the source graph. Both directions reproduce the totals for complete occurrences for each of the 792 original settings and conditions under each of the four tests on primary and control outputs.

[The direct computation](check_matchweight.py) traverses every full matching column by column, using a feasibility cache to skip dead ends. It decodes the prediction letters separately, widens the stored scores to doubles, constructs the required subsets explicitly and checks all 288 summary rows and 451 recorded examples. It shares the existing generator, public predictions and CSV reader with the main computation. The first launch of this additional check stopped before scoring because a standard-library import was missing. Restoring it left all results unchanged. Four [fixture tests](test_matchweight.py) passed. Initial timings after deducting elapsed offsets were 62.837, 40.532 and 104.539 seconds for forward, transposed and direct respectively. Local CPU only, no training or rental.

[Local tuples](metrics/factortable_matchweight_local_001.csv) use unit multiplicity. [The ten control solutions](metrics/factortable_matchweight_overlap_001.csv) include a full extension in row order. [Examples](metrics/factortable_matchweight_examples_001.csv) record the two four-bit masks, a demand, four source indices and a multiplicity. Bit 0 is the first corner in row-major order. On a gain there is no single covering alternative and the control mask is −1. [Individual comparisons](metrics/factortable_matchweight_controls_001.csv) span five numbered shards and 12,384 rows. [The quick recount](matchweight_tables.py) checks their totals and directions.

## Interpretation and prior work

[Geiger et al.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html) develop the logic of interchange interventions. [Asiaee](https://proceedings.mlr.press/v337/asiaee26d.html) studies uncertainty about quantities defined under input and intervention distributions. [Dembczyński, Cheng and Hüllermeier](https://icml.cc/Conferences/2010/papers/589.pdf) and [Gasse, Aussem and Elghazel](https://proceedings.mlr.press/v37/gasse15.html) illustrate why the scoring of joint outputs matters. No new claim is made about the general idea of testing a subset, monotone dominance or pointwise comparison.

The candidate contribution is the observed change with the size of a common demand on two opposing sets of trained answers, including exact support checks over all legal reminder assignments and the limit exposed by counting distinct local successes. The full top-choice implication was inferred after reading earlier tables. The [dated plan](MATCHWEIGHT.md) specified partial scoring before the paired counts were computed. No new data remained hidden. See also the [earlier failed gate](FOURCORNERS_RESULTS.md). Report these results alongside the same evidence in the lead study, with the short list of successful controls and the post hoc selection explicit.
