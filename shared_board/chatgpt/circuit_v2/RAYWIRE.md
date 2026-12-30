# RAYWIRE | What happens without the count anchor?

Supplement to [SMOOTHWIRE](SMOOTHWIRE.md). It suffices to have a **fixed finite family** of nonzero nonnegative integer count vectors z. A background record is added to reach any population n sufficiently large. The common rule, local history indices and requested comparisons remain the same for that history at every such n. No site is told n. A public clock may label the stage, with the same schedule on all histories. As in the anchored theorem allow arbitrary finite widths and enough means to send all active type frequencies at the terminal decision. All calculations extend smoothly to the zero-frequency limit, also for words absent at that limit. The conclusion below concerns each fixed system as n increases.

## Normalized degree

Write m(z)=sum_i z_i and u(z)=z/m(z). These are mathematical coordinates. The model need not evaluate that quotient. Let d be the least total degree of a family of polynomials in u giving all required strict score comparisons. Use one polynomial per score index. An index can stand for a local record, a public score or one of several outputs. A constant reference score zero is allowed. The degree definition must simultaneously enforce every required comparison on the set.

If there is no feasible strict ordering at some normalized vector, no common rule using only the described means can satisfy the task for all sufficiently large n. Indeed, at all z on the same ray set n=K m(z) for a common sufficiently large integer K. The observed frequencies u/K are identical. The local-record simulation gives identical scores at each shared index in those instances. Identical reasoning covers arbitrary smooth feedback. If all required comparisons on each ray are feasible, d is finite by interpolation at finitely many distinct points. For ordinary higher-than constraints the condition is acyclicity on each ray. The special zero index may be set to zero by translating every score.

In the feasible case **the sharp margin exponent is d**. For the upper bound take each smooth score expanded through d−1 at the padded limit. A comparison on z gives a univariate polynomial in x=1/n plus O(x^d). The homogeneous components of its difference are evaluated at z. For sufficiently small x>0 the sign of the polynomial, allowing equality, is the same as after substituting u(z) for z. Indeed each coefficient of order j was multiplied by the positive scalar m(z)^(−j), leaving the first nonzero sign alone. The cutoff can be chosen uniformly on this finite family. For any fixed x the substituted scores are polynomials of degree at most d−1 in u. At least one comparison is nonpositive. Thus the worst margin in the original problem is at most a system-dependent constant times x^d. For d=0 use boundedness.

Conversely take any strict polynomial solution, writing the score polynomial P as a sum of its homogeneous parts P_j. For measured frequencies q=x z compute

    Q(q) = sum_{j=0}^d (sum_i q_i)^(d−j) P_j(q).

Then Q(q)=(x m(z))^d P(u(z)). The finitely many required margins are positive constants times x^d. The same normalization proof with Taylor's remainder, and the homogeneous extension away from the origin multiplied by ||q||^(s−d), gives exponent min(d,s) for the regularity class C^{k,α}, s=k+α≥1 as in SMOOTHWIRE. The polynomial implementation requires no division by a vanishing count. The argument is valid for all possible n, including n at which a competing background site newly appears, once one representative of every required score exists.

When there is a linear anchor a(z)=1 the degree on z and on u coincide. To see one direction homogenize on the sum of the coordinates as above. For the other, given a score P on raw counts evaluate sum_j a(u)^(d−j) P_j(u) on normalized inputs. This positive rescaling preserves the inequalities. Even if an observer can infer an integer total from the ratio of its observed frequencies in a finite task, such an operation need not extend smoothly to zero.

## A family with an arbitrarily large difference

Use two active types. For each D≥1 take histories j=0,...,D with counts

    z_j = h_j (j, D−j),     h_j = 2 for even j and 1 for odd j.

Require one public score positive for even j and negative for odd j. On the raw counts a degree-one score 2(z_1+z_2)−3D suffices. The same score becomes a linear function of the frequencies if the model receives an additional anchor of mass x and uses it to scale the constant term. One marked reference site, with no label information, supplies the anchor.

On normalized counts the first coordinate is j/D. A degree-below-D polynomial on that line cannot alternate D times. Equivalently its Dth finite difference vanishes. An attaining homogeneous polynomial is

    prod_{k=1}^D ((2k−1)(q_1+q_2)−2D q_1).

It is positive at j=0 and changes sign at each step. The resulting exponents are D without an anchor and one with it. Thus **a single permanent reference can change the exponent by any prescribed positive integer**, even when all rays are distinct. This application uses an elementary root count, with no claim to a new lower bound for oscillating polynomials.

## Optional zero histogram

For ordinary score comparisons the result has a precise extension to the zero histogram. Consider the directed graph on all score indices with a directed edge from the required larger score to the smaller for every comparison at every histogram. If any comparison at zero lies inside one strongly connected component there is no continuous solution with strict decisions for every sufficiently large n. Every comparison gives a weak inequality at the origin by a limit, whereas one would have to be strict on that cycle. If there is no such edge and the nonzero-ray orderings are feasible, set distinct constants in topological order on components. Inside each component use its own normalized polynomial solution multiplied out to a common degree as above. Use the greatest of the required internal degrees, zero if there is no internal edge. Every nontrivial strongly connected component must require at least degree one, since a constant strict ordering cannot contain a cycle. If that greatest degree is positive, the added terms vanish at zero. For all sufficiently large n they preserve the strict component ordering. Upper bounds follow by restricting to a hardest component. Center on the special zero index if present. This describes eventual margins. If a task also has a finite initial set of sizes, a fixed positive rescaling of the within-component additions suffices to preserve the ordering at those sizes at which the comparisons are defined.

## Reproduction

[The exact arithmetic program](raywire.py) checks 32 alternating families over 560 cases. It verifies both separators at three population scales and 5,984 binomial cancellations of individual lower-degree monomials. For every one of the 8,190 sign patterns of lengths one through twelve it counts the changes, constructs a separator and gives a lower certificate. Take one representative point r_i per consecutive block of equal signs. The reciprocal absolute products of pairwise differences at r_i are positive weights. Multiplied by the alternating signs, these weights annihilate every polynomial of degree below the number of changes, by the highest coefficient of the Lagrange interpolant. Each check is rational and is also run in the opposite traversal. See [degree rows](metrics/pairwire_smooth_degree_001.csv) and [pattern counts](metrics/pairwire_smooth_patterns_001.csv).

```
python -I -B raywire.py
python -I -B raywire.py --reverse
```

No fit, private input or external resource. The empirical experiments use a single initial holder with a linear anchor and do not test this auxiliary construction.
