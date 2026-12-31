# SAMEORDER | Counts in the remaining assignments

[Prediction and definitions](SAMEORDER_PARTIAL.md) · [Implementation](sameorder_partial.py) · [Tests](test_sameorder_partial.py)

The unit is a paired hit on one address in one assignment. Analyze each rectangle separately. In the forward traversal form a bitmap of all assignments in which the rectangle has **at least one failure**. For every winning ordered pair count the bits shared by that bitmap and the two incident edge membership maps. This counts just the hits to be retained. In a fresh process with swapped assignment axes, reversed traversal, a second winner decoder and different block size, take the intersection of the success bitmaps for the four corners. Subtract the weights found in this complete set from the independently saved full pair counts. Both procedures must yield identical integers on every arc.

A block with original totals T,L,S has U = T − 4L surviving hits. Its order on the surviving graph has cost R and must satisfy 4R ≤ U. Verify the new optimum and separately verify the earlier full optimum. Require agreement on T, L and S with the saved orders and their panel sums. Check the order realizing each cost on the other set of weights too. For a hit, weight = kept + dropped, and at each corner the total dropped is exactly L. The loss unexplained by the two costs taken separately is E = S − L − R, between 0 and 2L. The [original order convention](SAMEORDER_PROOF.md) is unchanged. The weights records include only original winning pairs with positive mass. Ignore rows with zero kept weight when constructing the surviving graph.

### A useful control

In the [common-matrix example](SAMEORDER_DENSITY.md), E always vanishes. At a given one of H, each of its four arcs has weight h. Whichever corner is fixed there, its dropped weight is the number of all-one submatrices containing that one. The other row and column of the submatrix are uniquely assigned to the other roles. Subtracting this count leaves the same weight on all four arcs. The disjoint cycle argument and one cyclic order attain one quarter of the residual mass. Thus R = (T−4L)/4 = S−L. A positive E requires some departure from that symmetry, though zero E alone does not establish it.

### Tests before the new measurements

We checked the two-assignment example, enumerated all 3,628,800 orders of the ten active vertices of the example attaining the bound 2L, checked 36 small graphs by direct permutations, checked the common-matrix identity for 656 binary matrices of four sizes and rejected malformed inputs. One first test of an invalid arc failed on the type of rejection. An arc not present in the original graph raised a missing-key error instead of a failed containment check. We made membership explicit before looking up the weight and ran the suite again. This affected only the handling of malformed records. The five tests then passed.

~~~text
python -I -B test_sameorder_partial.py -v
python -I -B sameorder_partial.py
python -I -B sameorder_partial.py --reverse --elapsed E
~~~

Replace E in the last command by whole seconds already consumed rounded upward. On first archive creation only, append --write to the forward measurement. Python with NumPy suffices. No weights or new training are involved. Keep the time and space limits in [the diagnostic plan](SAMEORDER_PARTIAL.md).
