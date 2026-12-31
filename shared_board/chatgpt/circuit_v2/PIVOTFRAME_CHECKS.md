# PIVOTFRAME | Reconstruction instructions

The [secondary protocol](PIVOTFRAME.md) preceded any opening of the new predictions. The [first analysis](RULEPATCHR_CHECKS.md) supplies the predictions, and the [cycle analysis](BICOLOR_CHECKS.md) supplies independent counts to compare. Use assertion-enabled CPython 3.13.14 and NumPy 2.5.5, one worker and one math thread.

~~~text
python -I -B test_pivotframe.py
python -I -B pivotframe.py
python -I -B pivotframe.py --reverse --elapsed SECONDS
~~~

Replace SECONDS by the elapsed seconds printed by the first scoring command rounded up. The first archival pass alone uses --write. The two traversals must return identical records. Do not run the tests with -S since they use NumPy through the common enumeration tools. The five artificial tests include all 64 availability subsets of an illustration, two different choices of neighbours with no common one, a repeated label, an otherwise valid right angle with no fourth corner, inactive pivots, missing pairs and a tied decision. These are tests of the code only.

## Numbers to check

For each source matching select the row donor at the pivot and the column donor at the pivot. Moving from the pivot to the row neighbour preserves exactly the first donor vector, and moving to the column neighbour preserves exactly the second. Use the same matching to supply the four source roles throughout a full frame. Some edges can supply both row and column components at different questions. For a given target the two edges must be distinct. No target is in the source graph. The pivot original label does not count in the five.

The procedure first verifies casewise invariance against both augmenting paths and exhaustive counts of matchings, using [the two-way comparison](bicolor_exam.py). For each changed cell there are at most 22 × 22 options for the other row and column. The first computation tries them directly. The second enumerates side neighbours and independently works backwards from opposite cells. In both, the four points are indexed as pivot, same row, same column, opposite. For a common frame the program checks that finding frames on the intersection of fixed cells gives exactly the intersection of the full frame sets. Reusing a pivot with different witnesses does not qualify.

The file prefix under metrics is factortable_pivotframe_. Each group has one row in groups and 23 in positions. The controls and orientations follow [the original conventions](RULEPATCHR_CHECKS.md). Group records with split geometric ignore the models entirely, using every target and all 277 unchanged practice cells. Otherwise a seed of zero denotes the intersection over the three starts, never an additional initialization.

* F and C count paired fixed exceptional and ordinary addresses respectively. H and J count unique paired fixed pivots with a valid pair of sides or a full frame. Sides and frames are counts of all those witnesses at fixed pivots. Complete flags J = F > 0. Any_frame flags J > 0. There are three geometry groups, 324 fits with conditions and 108 cross-start records. These use 36 networks total.
* Positions gives local counts and the lexicographically first example at each of the 23 pivots, including those that fail. Missing witnesses have index −1. Counts here require only the other corners to be stable so that a nonzero number when fixed is zero tells us the neighbours were available. Only fixed pivots contribute to H, J and the witness totals.
* A valid frame excludes predicting the whole frame using only one source on a given matching. A weighted sum of distinct row and column contributions to the different class scores can still produce such a pattern. Requiring five distinct symbols precludes the particular two-symbol cancellation used by the other test on the same four addresses.
