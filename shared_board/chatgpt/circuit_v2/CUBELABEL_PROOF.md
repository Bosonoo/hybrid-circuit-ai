# CUBELABEL | Proof and verifiable records

See [the discovery record](CUBELABEL.md). A label is a strict winner, with one affine function per class. A positive margin over each rival is required, though its magnitude may be arbitrarily small. We test compatibility of the **winners** with those functions. This is different from verifying the actual logits or from summing the score differences of two patches. Prior work includes [separable partitions](https://doi.org/10.1016/S0166-218X%2898%2900142-5), [power diagrams](https://doi.org/10.1007/s10957-018-1442-y), [asummability](https://arxiv.org/abs/1603.00329) and [sequential separation](https://www.jmlr.org/papers/v26/24-1516.html). Our deletion operation retains no points for a removed class. This differs from Definition 5 of Chen and Muñoz Ewald, which retains representatives on prior hyperplanes.

## Claim 1. Five patterns on three bits

The five forbidden patterns in the [original specification](CUBELABEL.md) characterize the strict winners of affine scores on any subset of the three-cube. They are minimal under deletion up to the stated symmetries. Score coordinates and class names are free. There are 2,674 realizable partitions of the eight indexed vertices. Their vertices have not been divided by symmetry. Renaming classes does not change a partition.

Number the vertices from 0 through 7 by binary value. Group them by colour. In each row below redistribute the indicated multiset of vertices among the same colours. Digits are individual vertex indices. Bars separate colours. Every occurrence changes class.

| Shape | Original | Replacement |
|---|---|---|
| Face | 03 / 12 | 12 / 03 |
| Central | 07 / 16 | 16 / 07 |
| Triangle | 007 / 124 | 124 / 007 |
| Triple | 27 / 34 / 56 | 36 / 25 / 47 |
| Four | 05 / 12 / 36 / 47 | 14 / 03 / 27 / 56 |

Within each colour the number and coordinate sums stay fixed. The sum of assigned scores must therefore stay fixed. Every change strictly decreases it, a contradiction. Translations corresponding to bit flips and permutations of coordinates preserve the argument. All 6, 6, 8, 24, 6 distinct placements respectively are checked. Omitting any single used vertex gives a feasible assignment by the constructive positive test. The first three types use two colours. The last two demonstrate why checking pairs alone is insufficient.

For sufficiency [the constructor](cubelabel.py) enumerates the 4,140 restricted growth words of length eight. A word is the indexed list of colours numbered in order of first appearance. It records a smallest set meeting all forbidden placements in each word and a sequence of strict one-class cuts after those vertices are deleted. The [separate verifier](cubelabel_verify.py) checks the number against the Bell recurrence, uniqueness, canonical form, all placements, and that no smaller hitting set exists. Each cut is a displayed integer affine form on signed coordinates, with absolute values between 1 and 8 on the cube. For a list of m classes multiply the j-th form by 9 to the power m−j, counting from one. At a point of that class earlier forms are negative and later ones too small to win. Check the actual simultaneous scores at every retained point. The check uses witnessed cuts only, with no assumption about a maximum possible coefficient size.

For partial labels, fill each missing vertex with a separate fresh colour. No forbidden pattern uses a singleton, so this cannot create an obstruction. After classification discard the fresh scores. The all-missing case is vacuous. Conversely each occurrence must lose at least one specified label to become feasible. A realizing system on the remaining vertices can be perturbed to break all remaining ties without changing any specified winners, using just the original classes. A finite union of proper equality hyperplanes cannot contain an open ball. Thus minimum hitting size is the minimum number of labels to change. Counts at distances 0, 1, 2, 3 are 2,674, 1,388, 77 and 1. The unique last partition has four differently coloured pairs of antipodes. For k fixed possible names, multiply each row in [the count table](metrics/cubelabel_counts_001.csv) by the falling factorial with length equal to its class count before summing.

## Claim 2. Eight arbitrary binary points

For a finite set of at most eight distinct binary vectors, in **any** dimension, their classes admit strict winning affine scores if and only if one can delete whole classes successively, each time strictly separating that class from all remaining ones with a single affine test. A final remaining class is free. This bound is sharp with three classes and four coordinates.

A deletion order suffices on any finite sample by rescaling the tests to give the first successful test priority. In the other direction suppose an affine realization gets stuck after some deletions. Retain only the stuck part, with n points, k classes and affine dimension d. At least three classes remain, since subtracting two class scores separates their winners. For each remaining class its convex hull intersects the convex hull of the other classes, or a strict separator would exist.

For class c subtract a convex representation of such an intersection point by other classes from one by c. Call the coefficient vector u(c). It lies in the nullspace of the augmented point matrix with columns (1,x). It is nonpositive outside c. Its dot product with the vector of actual winning scores is strictly **negative**. Indeed the score of c itself has zero dot product and strictly loses wherever the coefficients are negative. These k vectors are linearly independent. Otherwise put positive and negative terms on opposite sides. At each point at least one side omits its class, making their common coefficient nonpositive. Each side sums to zero, so this common vector vanishes. The strictly negative dot product rules out any nonempty side. Hence n ≥ d+1+k, giving d ≤ 4. Select d original coordinate rows forming a basis with the constant. This projects injectively to d binary coordinates with an affine inverse on the sample. All score comparisons and separations are preserved.

Up to three coordinates, pad to three bits and complete with new singletons. To see that such a completion cannot invalidate the check, any affine realization on the occupied vertices extends to new singleton labels. Give each missing vertex a sufficiently high own score there and arbitrarily low scores elsewhere, using affine Hamming distance from it. Claim 1 now supplies a deletion list on the completed cube. Restriction contradicts getting stuck.

At d = 4 necessarily n = 8, k = 3 and no class is a singleton, since a single binary point is exposed. The two possible size profiles are 2,2,4 and 2,3,3. [The second construction](cubelabel_four.py) uses 74 supports modulo bit flips and coordinate permutations and all 490 partitions of each support. [The checker](cubelabel_verify.py) enumerates all 12,870 supports through disjoint symmetry orbits, regenerates the 490 possibilities from the Bell words, and verifies either an actual first separator or an impossibility certificate for each. Among the 36,260 representative cases, 3,013 use a certificate. The rows of [its integer matrix](metrics/cubelabel_trades_001.csv) sum to zero in each column and each row annihilates the augmented points. Only the point's winning class can have a positive entry. At least one entry is negative. The conserved sum contradiction above applies. The third row is minus the sum of the two recorded rows. The certificate leaves no possible stuck case. No claim that all first cuts were found is needed.

For sharpness take the [nine indicated points](metrics/cubelabel_nine_001.csv) in four bits a,b,c,d from least significant to most significant. The three scores are 0, 1 + 10a − 2b − 8c − 2d, and −1 + 6a + 2b − 10d. Each has three strict winners in that set. The respective winner pairs (4,15), (0,13), (2,5) have the same midpoints as (6,13), (5,8), (3,4), respectively, whose endpoints have other colours. Hence no first deletion is possible. Strict winners extend to the whole four-cube with the same functions.

## Reproduction

Use Python 3.13, one thread, no environment-specific dependencies. In this directory with assertions enabled use the following. Include prior time in cumulative whole seconds with `--elapsed` on successive steps for the two-hour project budget. On the original creation pass each generator or separate application also used `--write` once. By default they compare with the archived files without changing them.

```text
python -I -B cubelabel_verify.py
python -I -B test_cubelabel.py
python -I -B cubelabel.py
python -I -B cubelabel.py --reverse
python -I -B cubelabel_four.py
python -I -B cubelabel_four.py --reverse
python -I -B cubelabel_apply.py twoinks
python -I -B cubelabel_apply.py twoinks --reverse
```

The first command is an independent mathematical check using only the seven certificate files. Reversal of traversal in the generators is a repeat, not an independent implementation. The final two commands re-create all indexed cells without the model and [score the coded decisions](cubelabel_apply.py). A separate invocation with `splitink` in place of `twoinks` is for use only after the entire second cohort passes integrity checks. The analysis does not pool across experiments or change the previous outcomes. Each cube can have a different affine classifier. Enforcing one common scoring rule for multiple donors is a stronger question.
