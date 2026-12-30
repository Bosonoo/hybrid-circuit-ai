# TWOWIRE | A two-date exchange when several symbols occur only once

30 December 2026 UTC. A sharp scalar extension of the calibrated [MARKWIRE](MARKWIRE.md) problem. Earlier constructions for one unique opening symbol and for a repeated alphabet have different counts. It is tempting to give every unique symbol just one address. That prediction can fail by a factor tending to two. Here is the exact result at two dates, with a short finite certificate as part of the proof.

## Model and statement

Use one silent scalar mean at each of two dates. That means marked sites send values in [0,1], and unmarked sites transmit zero. Two sites exchange their symbols on each date, including equal symbols and repeated contacts. Each site knows its own opening symbol and its own marks so far. Everyone receives the same mean with an additive error of magnitude at most δ/n after each exchange. As before x=1/n is given exactly by initial calibration. There is no other measurement, private address, external comparison fed back or correction. A send is a continuous function of real inputs at the limiting histories, with fixed functions and parameters as n varies. The output is a locally scored symbol, for example one positive entry against negative entries for the other symbols. Require correct outputs for every history and error at the second date or, equivalently for the answers below, after both dates.

There are q≥2 symbols in the opening alphabet. Exactly s are singletons, 0≤s<q. One remaining symbol is the growing background. Every other symbol has a fixed known count at least two. The background has at least two copies. The number n can grow arbitrarily with other counts held fixed. After identifying a color at the last date, no identification of the physical source is required.

**Theorem.** The supremum of δ is 1/(2P). These are all cases, with equality referring to the closed intervals on both dates.

| Alphabet | Singletons | P | Equality |
|---|---|---:|---|
| all q | 0 | 2q−1 | yes |
| all q | 1 | 2q−2 | yes |
| 3 | 2 | 3 | no |
| 4 | 2 | 5 | yes |
| 4 | 3 | 4 | no |
| 5 | 2 | 8 | yes |
| 5 | 3 or 4 | 7 | no |
| q≥6 | 2 through q−1 | 2q−2 | yes |

With q−1 singletons and q≥6 the immediate record count would give P=q. The actual P=2q−2 is strictly larger. This difference arises already on **strict** radii. It is separate from the issue of attaining a given limiting radius.

## Two constraints on the same labels

Write a local history just before the second date as (c,h), with h the first mark. Except when q=2,s=1, any two distinct histories other than the two of the same singleton can coexist carrying different symbols. For h=0 on both, leave them untouched. For h=1 on both, exchange the two symbols. In these cases they began different. With one marked history, give it a partner whose symbol differs from the unmarked one. If necessary use the third distinct symbol. With only two repeated colors a spare of the required color exists. These constructions allow a further untouched background site J. The excluded binary case has its sharp value and closed construction in GRIDWIRE. A marked singleton in that case always becomes background. We need no full-history claim for it.

Measure limiting sends in units of 2δ>0 and put L=1/(2δ). The limiting sends belong to [0,L]. Their values exist because both means tend uniformly to zero as n grows. The limiting second send for a given history does not depend on **which** first exchange occurred elsewhere. Whenever two histories coexist with different symbols their limiting second sends must be at distance at least one. Otherwise compare either as the partner of J on date two. Use an identical earlier transcript. The second receipts can be made equal for large n, despite opposite requirements. The same argument works if only the last answer is scored.

Call a singleton *merged* for the converse if its two limiting second sends differ by less than one. Let t be the number merged. Keep one record of each merged singleton and both records of every other symbol. All these 2q−t points are separated, giving

    L ≥ 2q−1−t.                                            (1)

Let u_c be the first send in the same units. At every sufficiently large finite n, distinct first sends for different colors must be separated by **more** than one. To see this, give a fixed background site one of two different first partners, then give it the same fresh second partner. With identical first receipts it cannot tell them apart, and on date two the affected original partners are both silent. The last partner must recover the changed color.

Admissible first pairs are unordered pairs of distinct colors and a self-pair for each repeated color. Suppose two distinct such pairs have first sums within one unit and at least one contains a merged singleton. If they share that singleton, spacing of the first letters already forbids this. Otherwise make the first receipts identical and on date two query that singleton by trading it with J. It has a different current color in the two worlds. Its second sends differ by less than a unit for all sufficiently large n, since the singleton is merged. All other potentially changed sites except this singleton are silent on the second date. This makes a matching second receipt possible. It follows that in the limit

    |u_a+u_b−u_c−u_d| ≥ 1                                 (2)

for any distinct allowed pairs with at least one incident to a merged color. At all sufficiently large finite n the inequality has to be strict. There are finitely many pairs, so one population threshold works for the whole system. The first send can depend on the initial scale, which does not affect this argument.

Conversely, given [0,L] labels obeying the closed first-letter separations and (2) for selected singleton colors and obeying (1), strictly smaller noise is feasible. Transmit the normalized first labels. The first pair sum identifies any selected singleton in the exchange, including the other color if present. On date two use one separated level for each selected singleton. Use distinct levels for the two histories of each remaining color. A marked site subtracts its own level and identifies the partner's record. For a merged singleton, first-sum knowledge suffices. For any other marked-at-first partner, subtract its first label from the known first sum. This recovers the originally paired color. Unmarked-at-first histories have their opening color. The same subtraction computes the local answer after date one. As in MARKWIRE, use positive clipped tents around the scaled target sums and maxima over all hypotheses delivering the same label. At a strictly smaller radius these tests have positive clearance. The second send above depends only on the own flags.

## A real span lemma

Take q points at pairwise distance at least one on a line. Choose two of them A<B as protected. Among sums of two **distinct** points require every sum involving a protected point to be at distance at least one from every other pair sum. All other sums may coincide freely. The following lower bounds on the span suffice.

* For q≥6 the span is at least 2q−2.
* For q=5 the span is at least 7. With self-pairs also allowed at all three other points it is at least 8.

The bounds do not assume integer positions. In particular, just exhausting small integer rulers would leave a logical gap.

### Analytic part

Write the remaining h=q−2 points as x1<...<xh. Translate the minimum of the full set to zero and call its maximum D. Suppose D<2h+2. Let r be the number of remaining points below A, z the number above B and w=h−r−z. Reflect if necessary to make r positive whenever either outside group is nonempty.

Form the following positive distances.

* xj−x1 for j≥2, giving h−1.
* xi−A for xi>A, giving h−r.
* B−xi for xi<B, giving h−z.
* B−A by itself.

Within each list distances have spacing at least one. The last distance differs by at least one from each earlier distance, by spacing of the original points or comparison of A+xj with B+x1. For a cross-list conflict within strictly less than one, compare the corresponding sums.

1. Between lists one and two compare A+xj with xi+x1. The only possible exception is i=1 in list two, and only if r=0.
2. Between lists one and three compare B+x1 with xi+xj. Only i=j could escape. There is at most one such i with |2xi−B−x1|<1.
3. Between lists two and three compare A+B with xi+xj. Again only one index with i=j can escape.

After deleting at most 2+1{r=0} entries, the distances lie in [1,D] and are mutually separated by one. The original count is 2h+w. Therefore w≤3 when r>0, and if r=z=0 then h=w≤4.

Next place all 2h+1 protected sums and the following 2h−3 unprotected sums on [0,2D]:

    x1+x2, ..., x1+xh, x2+xh, ..., x(h−1)+xh.

This is a chain of 4h−2 mutually separated points after sorting. Each consecutive difference consumes at least one. The total unused length, including the two outside intervals, is 2D−(4h−3)<7. When r>0 one has x1=0 and A≥2r−2. Indeed the r points below A and their reflections about A/2 lie in [0,A]. By the condition on A+x1 a pair can conflict only when a point and its **own** reflection are less than one apart. This accounts for at most one deletion. At least 2r−1 separated values remain, proving the bound.

If 0<r<h, exactly r−1 sums in this chain fall below A+x1. These are the terms x1+xi with i from 2 to r. In particular xh>A ensures that no terms from the other end of the chain are counted. The unused length up through A+x1 is therefore at least r−1. The reflected argument gives at least z−1 at the high end if z>0. These intervals are disjoint, since A+x1<B+xh. If one group is empty we can still use its trivial lower bound −1. Hence h−w−2<7 and h≤w+8. Together these estimates give h≤11 in this case.

If r=h, then xh<A and we must allow extra sums below A+x1. The 2h separated sums A+xi and B+xi lie in [A,B+xh]. Consequently A−xh≤B−(2h−1)<3. Any extra term xi+xh below A must obey xi≤A−xh−1<2, since A+x1 is protected. At most x2 qualifies among i≥2. Thus at most h sums lie below A, so the unused length up to A is at least A−h≥h−2. It is less than seven, forcing h≤8. Reflection includes the case z=h. In all cases D≥2h+2 whenever q≥14.

Proof history. This final paragraph accounts explicitly for the case in which the two protected points lie on the same side of all the other points. The first archive of this note counted only r−1 terms below A+x1 even in that case. The bound, computer certificate and codebooks are unchanged.

### Finite part

The remaining cases are q=5 through 13 inclusive. Order the full set u0<...<u(q−1), including A and B. To disprove a position of span strictly less than the integer H, give each i<j an integer variable

    d(i,j) = floor(uj−ui),    j−i ≤ d(i,j) ≤ H−1−(q−1−j+i).

For i<j<k, d(i,k) equals d(i,j)+d(j,k) or one more. For i<j<k<l containing a protected point, the difference of the outer and inner sums is at least one in absolute value. Consequently either

    d(i,j)>d(k,l) and d(i,k)>d(j,l)

or the same two comparisons both point the other way. This follows from the two ways to subtract the **same** two real sums. When j=k and the self-pair is legal the comparison still applies. Rounding the positions individually would be invalid. Floors of positive distances preserve the implication from a difference of at least one.

The finite verifier needs only these necessary conditions. No assertion that a surviving integer solution is realizable is used. For each protected pair of ranks up to reflection, branch on one integer at a time after tightening each interval by the triangle bounds and forcing the opposite orientation whenever one direction of an outer-inner comparison becomes impossible. A branch closes when a lower bound exceeds its upper bound. The stored tree gives all branch variables and inclusive ranges. An independent checker enumerates legal pairs directly and propagates signed linear inequalities to reject every leaf or fail verification. It uses neither the solver's choice of branches nor its formula for collecting quadruples. See the commands below.

## Applying the lemma

With no singleton, (1) requires 2q−1. With a single singleton it gives 2q−2. For q≥6, selecting two or more merged colors invokes the span lemma and again requires 2q−2. At q=5 any two merged colors force a span of at least 7, and if there are just two singletons they force 8. At q=3,4 take t≤s directly in (1). The binary exception has the separate competing set of size three from MARKWIRE. These observations prove all the lower bounds on P.

Here are explicit first labels achieving the strict-radius results. Colors without the singleton designation are repeated, with at least one background. An ordinary row can designate any additional flexible color as singleton. The labels of merged colors are specified separately.

| Case | First labels | Merged labels |
|---|---|---|
| s=0 | 0,1,...,q−1 | none |
| s≥1, P=2q−2 | 0,1,...,q−2 and 2q−3 | 2q−3 |
| q=3, s=2 | 0,1,2 | 1,2 |
| q=4, s=2 | 0,4,1,2 | 1,2 |
| q=4, s=3 | 0,1,2,4 | 1,2,4 |
| q=5, s=3 | 0,1,2,4,7 | 4,7 (the label 2 is also a singleton) |
| q=5, s=4 | 0,1,2,4,7 | 1,2,4,7 |

The lists order the repeated colors first. In the second row take the smaller labels up through q−2 in ordinary increasing order and do not duplicate the final label 2q−3. For q=2 this gives 0,1. All sums involving the last label there lie above all sums of the smaller labels. For the exceptional rows verify (2) directly. In particular for q=5,s=3 the sum 1+1=0+2 is permitted, since neither 1 nor 2 is merged. The number of second-date levels is at most P+1 in each case. Denote their indices by d. Use the first labels divided by their own maximum on date one and d/P on date two for the strict construction.

## Closed endpoints

### The four negative cases

At q=5 and s=3 or 4, equality at P=7 requires at least two merged colors in (1). At each sufficiently large fixed population the first scalar sends would satisfy **strictly** the separations of the span lemma. Shrinking that finite set by a common factor just below one preserves the weak inequalities but gives span less than 7. This is impossible. The argument depends on the strict finite-n separation, even if limiting values could have reached the lower bound.

At (q,s)=(3,2) or (4,3), condition (1) would require all singletons merged. In the limit the q+1 second labels, including both histories of the background, must occupy the whole scalar grid 0,...,q in units of 2δ. Either history of any given singleton must have the same limiting position, since one may choose either representative and the others occupy every other position.

First exchange two background sites. Then consider q−1 other worlds in each of which a different singleton exchanges with a background site. In each world keep a spare background receiver J, and take a population sufficiently large that all q+1 second labels are available among its potential partners. In each world exactly one pair of the q+1 labels delivers the same color. It consists of an unmarked background record and one other record. As the world varies the other record takes **every** other position. At fixed earlier receipt, two sites delivering different colors to J must have second sends separated strictly by more than one unit. The limiting grid order persists at large n. Thus if the unique equal pair is nonadjacent in this order, every adjacent gap must exceed one, impossible on the available span. A position on a line cannot be adjacent to all q≥3 others. This proves nonattainment.

### All positive cases

For the remaining rows the maximum first label is strictly below P. Recover the first sum exactly at scale x at the closed radius. For the q=4,s=2 case the two unmerged colors have labels 0,4. In all other positive cases the unmerged labels are consecutive, starting at zero. Number the second levels 0 through P so that the marked-at-first record of the lowest unmerged label is next to the unmarked-at-first record of the highest. If q=2,s=1 use the order marked background, unmarked background, singleton.

For each first sum, attach to every second level the color it could deliver or an absence mark. The result is unambiguous by first-level separation and (2). We can overallow unused **unmarked** histories of repeated colors. We need one adjacent gap whose endpoints include an absent level or deliver the same color. When a marked-at-first record of an unmerged color is absent this is immediate. If they are all possible and a merged symbol participated, its entire first pair is known, so there can be only one unmerged color in all. In that binary case the unmarked background and the singleton deliver background. In all other cases of full coverage the lowest and highest unmerged labels must each be capable of participating with another unmerged label. The only possible first sum is their sum. Hence the two records put next to one another deliver the same color, or one is absent.

Let c be the lower index of a usable gap. With e=x/(P+1), replace index d on contact by

    f(d) = d + de          if d≤c,
           d + (d−P)e      if d>c.

Send f(d)/P. The two outside endpoints stay at 0 and P. The single contracted gap has length 1−(P−1)e>0, and all other gaps have length 1+e. Different possible answers are therefore separated by at least 1+e, including when a pair spans the contracted gap and another gap. Subtract the self signal from the scaled received pair. As in VERGEWIRE, use the positive part of x(1+e)/2 minus distance to the candidate center x f(d), gating away absent labels. Take maxima per color. Every wrong color has zero value, while the right color has at least xe/2. Double each value and subtract the maximum to obtain strict signs. The score of an unmarked site can be its earlier signed score. The first sum is represented by indicators of height x. The selected offset in the send is a constant times one of these indicators, and its use in the scaled receiver requires a product with x. These functions are locally Lipschitz, including at the limiting transcript. No public indicator needs to become unit height.

## Literature boundary

Distinct restricted sums, distance rulers and edge-sum distinguishing graph labelings are established subjects. The real span lemma above concerns a particular asymmetric requirement. The sums on pairs incident to either of two distinguished vertices must be separated also from **all remaining pairs**, even though those remaining sums need not be distinct among themselves. Simply deleting the other edges changes the condition. The two-date tradeoff further uses the separate charge for distinguishing both histories of a singleton. Nothing in the certificate claims discovery of the underlying sum-set or graph-labeling problems.

The graph sum-labeling literature includes [Bollobás and Pikhurko (2005)](https://doi.org/10.1016/j.ejc.2004.04.008), [Bok and Jedličková (2021)](https://doi.org/10.14712/1213-7243.2021.010) and [Axenovich, Caro and Yuster (2023)](https://doi.org/10.1016/j.ejc.2023.103712). For a different counting question on rulers and orientations see [Beck, Bogart and Pham (2012)](https://doi.org/10.37236/2741). These comparisons do not establish priority.

A closely related real-variable comparison is [Notik, Golomb rulers with real marks (2026 preprint)](https://arxiv.org/abs/2611.22656). That work treats separation of all positive differences from one another and from zero, with exact certificates through ten marks. Our ordinary comparisons protect only particular sums, but also compare each of them with the remaining sums, which can coincide among themselves. We do not infer that optimizing over integral points suffices. The floor-of-gaps test is a one-way relaxation.

## Reproduction and checks

Run in this directory with Python 3.13, standard library only. Keep assertions enabled.

    python -I -B test_twowire.py
    python -I -B twowire_confirm.py
    python -I -B twowire_check.py
    python -I -B twowire_check.py --reverse

* The [certificate table](metrics/pairwire_two_proofs_001.csv) contains 202 roots after reflection, 12,224 nodes and 8,639 contradictions. The largest branch depth is six. Each hexadecimal tree encodes one byte 00 for a contradictory leaf. Otherwise read three unsigned bytes, variable index iq+j, lower and upper inclusive. Recursively read one child per value. The [independent verifier](twowire_confirm.py) checks complete coverage of all ranks, branches, leaves and bytes. It builds the signed constraints from actual pairs and runs them also in reverse order. Missing, truncated or corrupted certificates should never be treated as evidence of a bound.
* The [codebook checks](metrics/pairwire_two_book_001.csv) cover every alphabet size from 2 through 18 and every legal singleton count, 170 settings. They check 101,090 feasible first-sum and second-record entries and 55,402 witnessed competing pairs, including the smaller binary conflict set. They also check the chosen contraction and the gaps in the resulting levels for two values of x.
* The [full evaluations](metrics/pairwire_two_trials_001.csv) try every ordered pair of exchanges up to relabeling sites with the same opening color on the specified inventories through q=5. They include repeated pairs. Additional evaluations with large inactive populations through q=9 sample second contacts by their earlier roles. Use four background sites before padding, two of each other repeated color, one of each singleton and, in the large test, 10^22 further inactive sites counted once for scoring. The two errors range over all four endpoint sign choices. At a closed positive result use the full critical radius. At a nonattained result use a relative slack of 10^(−25). There are 4,049 histories including overlapping conditions, 16,196 error trials, 412,840 local symbol comparisons and 2,836,936 output sign checks. All use rational arithmetic. Both traversal orders match all three tables. The two runs took 133.55 and 135.11 seconds through the last table on the shared local workstation. All nine unit tests passed.

The verifier can be run without the search module. The measurement driver uses `--write` only to create absent tables and always checks agreement with existing ones. No private data, fitted parameters, rental or stochastic confidence interpretation. This theorem is limited to two dates with one silent scalar observation per date. A private idle contribution on date two could itself communicate information about the first pair. No application of (2) in that different model is implied.
