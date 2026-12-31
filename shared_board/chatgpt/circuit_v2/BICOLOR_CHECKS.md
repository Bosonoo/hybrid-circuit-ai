# BICOLOR | Candidate counts and independent checks

The [protocol](BICOLOR.md) was archived at [382](https://github.com/Bosonoo/hybrid-circuit-ai/commit/e5b05c6ec95a56aa0c79a448702350029e2f51b3) before the geometric count. The extra test concerns an obstruction to additive scores. The model predictions were not used for the calculations below. No results of the current training have been inspected.

## The strongest condition is already impossible

| Table in draw order | Left lengths 4 / 6 / 8 | Right lengths 4 / 6 / 8 | Possible pivots in both |
|---|---:|---:|---|
| 3768262094 | 3 / 0 / 0 | 3 / 0 / 0 | None |
| 2294641753 | 5 / 1 / 1 | 7 / 2 / 0 | 26 and 95 |
| 3658201976 | 6 / 0 / 0 | 1 / 2 / 0 | None |

No longer cycle met the condition. The entries count cycles. Here each uses a different exceptional cell within its version. The two versions of a table share the underlying rule and practice coordinates but assign different exceptional symbols. Consequently a cycle can be available in one version yet impossible in the other. Only two of the 69 exceptional locations permit a cycle in both versions. Even a perfect predictor could satisfy the stronger condition in at most three of the nine comparisons. That prediction fails by design. All six versions have candidates for the separate test of a possibly different pivot per version. The three initializations per table reuse the listed opportunities.

## A hand calculation

Consider the first possible left-hand cycle on the first table. Numbers are the public identifiers. Its four practice indices are 59, 179, 277 and 33. Row 16 at column 3 normally maps to 20. The left-hand version changes it to 3.

| Row | Column 3 | Column 1 |
|---|---:|---:|
| 16 | 3 | 7 |
| 12 | 7 | 3 |

Let x be the difference between the two row contributions to the score for 3 versus 7. Column 3 requires x positive. Column 1 requires x negative. No choice of scores can satisfy both. This illustrates a candidate. It counts only if the swapped states give the required winners under **every** allowed matching and the opposite treatment also recovers its own answer every time at index 59.

## Reproduction

Use isolated Python 3.13 with assertions enabled. The candidate enumeration needs only the standard library. The four software tests also use NumPy.

~~~text
python -I -B bicolor.py
python -I -B test_bicolor.py -v
~~~

The first command matches each algebraic candidate to a separately computed alternating path in the label matrix. The [tests](test_bicolor.py) check a full and a partial comparison for each of 54 settings on small tables of prime orders 3 and 5. These use all row and column lists in the brute force oracle. The source test checks positive pair counts by direct permutation enumeration in 15 graphs of orders 3 through 7, plus both algorithmic orders. Known answers test paired anchoring, a spoilt cycle, an invalid certificate, a tie and a failure on the last permitted pair. All four tests passed.

Once [the main results](RULEPATCHR_CHECKS.md) are available, repeat the following from this directory. Replace SECONDS with the elapsed time for the first invocation rounded up. The initial archive alone uses --write on the first command.

~~~text
python -I -B bicolor_exam.py
python -I -B bicolor_exam.py --reverse --elapsed SECONDS
~~~

The [examiner](bicolor_exam.py) checks which donor pairs occur in a complete matching in two ways. For each practice cell it compares extendability using augmenting paths with co-occurrence counts from every matching. It checks ordinary cells separately on each version, compares the paired exception counts against the earlier analysis and regenerates the witnesses by following the two colours on the surviving cells only. The file group factortable_bicolor_groups records every test and control. In factortable_bicolor_witness each row identifies one geometrically possible cycle, including failures. The indices are practice positions prefixed by a single i and separated by hyphens in traversal order beginning at the exceptional position. A shortest length of zero denotes no witness.

## Relation to earlier methods

Cancellation is a standard way to test an additive explanation. See [Harrison-Trainor, Holliday and Icard](https://math.berkeley.edu/~mattht/papers/cancellation.pdf) for cancellation in comparative probability. [Zhang and colleagues](https://www.kdd.org/kdd2019/accepted-papers/view/axiomatic-interpretability-for-multiclass-additive-models) study additive multiclass models. The cycle structure of Latin squares is also classical, including the prime cyclic example discussed by [Allsop and Wanless](https://arxiv.org/abs/2211.13826). Those subjects supply context. The question here is which changed answers, together with the surrounding unchanged decisions, exclude **every** pair of separate additive donor scores for **each** permissible assignment.
