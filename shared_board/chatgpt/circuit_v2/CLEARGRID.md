# CLEARGRID | Is the hidden rule still determined by each noisy practice table?

30 December 2026 UTC. Additional teaching-data diagnostic for [RULEPATCH](RULEPATCH.md). The question arose after specifying the primary test. The solver uses no fitted predictions. It is outside the registered test and changes no threshold. Its performance is never a score of a neural model.

## Motivation

Two networks see the same 300 questions and agree on 277 taught answers. On 23 questions they learn mutually different deliberate exceptions to a relabeled addition rule. If those exceptions make several different underlying rules equally compatible with the available examples, an unasked question may not have a unique answer even for a solver given the right family. This control asks whether such ambiguity actually occurs on each *individual* version. It uses neither its partner version nor the locations of the 23 changed cells.

**Result.** All six panels determine all 529 entries, including both untaught sets, under either of two separate promises about the errors. The original, unmodified table can be recovered from either corrupted version alone. The full reconstruction works knowing only the order 23, the two coordinate alphabets, the symbol alphabet and these assumptions.

1. The underlying complete answer table is Latin and satisfies the quadrangle criterion defined below. This includes the registered relabeled cyclic rule and permits independent names for inputs and outputs.
2. Among the supplied entries of each row at most one answer is incorrect. There is no requirement on the number in a column. **Alternatively**, guarantee at most one incorrect answer per column and leave the rows unrestricted. Transpose first in this version.

All six panels satisfy both promises. They solve to the same corresponding table on both axes. Consequently uniqueness here holds even in the union of the two error classes. Without a restriction on the rule or noise, observed labels alone do not determine arbitrary unseen labels.

## What the examiner can deduce

The quadrangle method is classical. In an array satisfying it, take two rectangles with three corresponding labels in common. The two remaining labels agree. For a relabeled sum this follows by working momentarily in the original coordinates. If the first three sums are a+b, a+d, c+b, the fourth is (a+d)−(a+b)+(c+b). Only comparisons of labels are required in the procedure. See Petr Vojtěchovský, [Reconstruction of Group Multiplication Tables by Quadrangle Criterion](https://doi.org/10.1006/eujc.2001.0548), European Journal of Combinatorics 22(8), 1159–1164 (2001), [open copy](https://arxiv.org/abs/math/0701697). Its general guarantee about at most n−1 holes would not directly cover these partial noisy instances. We use the criterion as a control on particular inputs, with no priority claim for the general method.

The [solver](cleargrid.py) accepts only the order, an iterable of possibly corrupt triples and the traversal direction. Here is the full argument for the row promise.

* A row with two observed copies of one answer must contain an error among those two entries. All observed answers in that row occurring exactly once are therefore correct. Retain just these entries of rows with a duplicate. Do not trust any unflagged row at this stage.
* For one parallel round, group all ordered rectangles with their top left, top right and bottom left entries known by that ordered triple. An already known bottom right symbol determines every other bottom right in the same group. Require every conclusion for a given cell to agree. Add them simultaneously, then repeat until every flagged row is complete. No entry inferred in a round is needed for another inference in that same round.
* Take two of those complete rows A and B in the observed column order. The assignment A(j) → B(j) over columns defines a symbol permutation f. Verify directly that f visits all 23 symbols starting at A(0) and returns after 23 applications. This is a check, not an inference from the number of examples.
* Now **every** row X must have a row f∘X. Fix a column j and find the row Y in that column with output f(X(j)), which exists by the Latin property. For another column l, choose columns u and v in A with A(u)=X(j) and A(v)=X(l). In rows A,B and columns u,v the third value B(u)=f(X(j)) agrees with Y(j). The criterion applied to this rectangle and X,Y at j,l implies Y(l)=B(v)=f(X(l)). The two rectangles can share rows or columns. If rows coincide in the two ordered pairs, the same reasoning is just equality. Since f has no fixed point the rows in each rectangle are distinct.
* Apply f repeatedly to A. Because the permutation is a single cycle on all symbols, this gives 23 different rows and exhausts the row set. At each column these possible rows have pairwise different answers. With at least three observations on every input row, at least two agree with the correct candidate and all rivals combined have at most one vote. Require agreement with all but at most one supplied observation. Verify the chosen rows form a permutation of the candidate set and check against the earlier conclusions.

Every deduction must hold in **any** admissible completion. Existence here follows from the registered generator and its known error pattern, which the [separate scorer](cleargrid_run.py) checks after the reconstruction. These are sufficient conditions. The method can abstain on other instances. All arguments apply to the transpose because the Latin and rectangle properties are symmetric.

## Counts

For each direction the displayed numbers are flagged lines, reliable entries, entries after the first round, entries after closure. All subsequent rows are then forced by the single cycle and agreement test. The flagging threshold is a duplicate, independent of the scorer's labels.

| Table | Version | Rows | Columns |
| --- | --- | --- | --- |
| 193051 | Left | 11, 121, 245, 253 | 10, 113, 213, 230 |
| 193051 | Right | 13, 141, 297, 299 | 14, 160, 321, 322 |
| 507667 | Left | 14, 165, 322, 322 | 10, 120, 224, 230 |
| 507667 | Right | 12, 130, 271, 276 | 17, 186, 391, 391 |
| 820993 | Left | 12, 139, 272, 276 | 14, 160, 322, 322 |
| 820993 | Right | 11, 120, 246, 253 | 16, 180, 368, 368 |

Each direction uses the corresponding support of 300 cells, with 7–18 observations per line over all trials. The solver recovers the undamaged rule at every taught cell and so differs from the noisy labels at exactly 23. It also recovers 115/115 monitoring answers and 114/114 reserved answers. There are three underlying tables, two dependent panels per table, and two solver paths on each. These do not give twelve independent trials.

### A failure of identification outside these cases

Take the whole addition table on five labels. In every row report the second column's answer also in the first column. There is at most one wrong entry per row. Both the original table and the table interchanging the first two columns explain all observations up to the promised error. Exhaustive enumeration of independent cyclic input and output relabelings after fixing the two input origins gives **exactly two different completed tables**. The solver stops without a conclusion. More raw observations by themselves are insufficient.

## Reproduction

Use standard-library CPython 3.13 with assertions enabled. From this directory run

    python -I -B test_cleargrid.py
    python -I -B cleargrid_run.py
    python -I -B cleargrid_run.py --reverse

Six controls check direct enumeration on the ambiguous example, a single missing entry, singleton certification, full-cycle reachability under relabeling, rejection and traversal agreement. Reverse mode also chooses the complete rows in opposite order. The [archive](metrics/factortable_cleargrid_001.csv) commits the sorted discrepancy coordinates and full predicted tables with digests. Only the initial write used --write. Neither solver nor scorer accesses a checkpoint, the neural trainer, online feedback or hidden states.

The lesson for the reasoning study is narrow. A known structural prior and a noise promise are sufficient on this particular sample. Neural practice has repeated exposure to the triples and a different objective. It has no requirement to complete rectangles, no access to a certified row and no outlier flag. The solver is a check of the information available in the data, with assumptions supplied to an examiner. It neither predicts an optimizer trajectory nor supplies any output to the learner.
