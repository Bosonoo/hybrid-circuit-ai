# SECONDWIRE | Choosing the first or second exchange in a causal priority problem

30 December 2026 UTC. Correction and extension of [WAKEWIRE](WAKEWIRE.md). This document supersedes its unrestricted causal claim. Preserve its incidence counts and stopping calculation as the first of two branches. No new training or change to the [TIDEWAY](TIDEWAY.md) observations. Independent verification below includes an example in which using the second exchange strictly improves the answer.

## Corrected result

In the [FIXWIRE](FIXWIRE.md) experiment an unknown site holds one token. Independently at each of T dates choose a uniformly random pair of different sites from n and mark both. With independent probability q the contents are exchanged. Each site has its own opening bit and mark history and sees the execution flags so far. Identical local scoring functions have no access to earlier rankings, named sites, counts, the ground truth or other sites. Success is strict precedence of the true holder over every other site by more than a fixed positive tolerance. Arbitrary priorities on local records can be spaced to give this tolerance. Complete means reaching that standard at every date. Terminal tests only the end.

Let K count real exchanges. Write p = Pr(K>0). For fixed T and q, the optimal local probability in each case is

    P = (1−2q/n)^T + 2p/n + C/n³ + O(1/n⁴).

The first term is the entire probability of no token movement. To obtain the conditional probability given a move, subtract this term and divide by its complement. Define A(k)=B(k)=0 for k≤2 and for k≥3 set

    A(k) = 2(k−1)(4−k),      B(k) = −4(k−2)(2k−5).

For terminal scoring C=E A(K). For complete scoring with all execution flags supplied at the start C=E B(K). These parts stand. For complete scoring with ordinary causal flags the corrected result is C=E B(K)−R, with the following **two** choices. The proof uses the permutation and incidence arguments of [WAKEWIRE](WAKEWIRE.md), corrected below. For growing horizons see [SHOALWIRE](SHOALWIRE.md).

* Before the second execution nothing has to be chosen. For k≤1 the cost is zero. At that execution choose a pivot, the first or the second execution. This choice persists. For later choices use only the execution prefix. Neither choice requires knowing which sites participated.
* Pivot 1. Accept at most one low partner, beginning with execution 2 itself. As a function of total executions k and accepted position b, the cost L(k,b) is zero if b=k, is 16(k−b)−12 for 2≤b<k, and is 4+16(k−2) if none is accepted. A position counts real exchanges only.
* Pivot 2. Accept at most one low partner beginning with execution 3. The cost is zero for k=2. For k≥3 it is 4+L(k−1,b−1), keeping the no-selection symbol unchanged. Equivalently the costs are 4, 16(k−b)−8, and 16(k−2)−8.
* R is the smallest expected cost, including the pivot choice. These costs apply to a coefficient in a population expansion. They are neither probabilities nor penalties handed to a model.

For four dates and q=1/5 the first family alone pays 84/625, the corrected optimum pays 72/625. The [counterexample](secondwire_example.py) proves the earlier claim false even without assuming the new optimum. Through three dates the two calculations agree. The small-n optimum can differ from the policy optimizing a coefficient.

## Why there are two branches

Use the reduction to distinct priorities across *different* columns, retaining tied copies. The origin is drawn uniformly after fixing the transpositions. Keep the opening site first until its first real mark. Let S count origins moving at least once and succeeding throughout. Let f count moved origins which return home at the end. The permutation bound gives S≤2+f for k≥1. Write the deficit as D=2+f−S. With fewer than two endpoint identifications f=0. Every policy attaining the expansion must achieve D=0 on disjoint patterns and each one-join pattern, with all inert marks on separate sites. As before we can omit every unmarked competitor from this necessary test. With no prior choices returned to the sites, omitting competitors can only enlarge the set of successful moving origins.

Use real dates 1,…,k. A singleton is a nonopening site with exactly one real mark. Write s for the highest singleton in the final order. Make the other pairs disjoint. In the disjoint case the two displaced successes must be the two origins of pair s. Therefore at every real prefix from s onward this same singleton s must lead. There is no such requirement **before** s, since both origins are then untouched. That was the error in the earlier argument.

For each i<s, join i and s at one site H. Write X for the i leaf and Y for the s leaf. The final permutation sends H→X, X→Y, Y→H. To achieve two displaced wins the double is below s but above all other singletons and X,Y are the two successful origins. This follows by deleting each possible origin from the ranking of nonopening scores. At the prefix ending just before s, the i leaf has already moved and must have succeeded on disjoint pairs. This forces singleton i to lead there. If s≥3 this is required for **two different choices** of i with the same public prefix. It is impossible. Thus s=1 or s=2 and its identity is fixed at the second real event. When earlier dates contain inert marks the proof uses the same disjoint inert sites on every comparison and discards their competitors.

For a later partner j>s, use the one-join argument from the historical calculation. The double sj must be high, above singleton s, or low, below singleton j with j the second highest singleton. In the high case the two origins are the common site and the j leaf. In the low case they are the common site and the s leaf. At most one later partner can be low. Once the j event occurs its assignment cannot change. On that one-join pattern there are at most two surviving displaced origins at every subsequent prefix. The two sets needed at the end differ. Thus a low partner is an irrevocable public-prefix choice. This is the source of the stopping problem.

## Necessary deficit for pivot 2

A calendar is a list of unordered pairs at the real dates. For the coefficient, orient each pair randomly and count partitions of the endpoint slots. With two identifications the possibilities are a repeated edge (multiplicity 2), a three-leaf star (8), a three-edge path with specified middle edge (8), or two disjoint one-joins (16). Additional isolated pairs are implicit. Sum the deficits with these weights. The return credit is 2k(k−1). The optimal advance deficit for the first pivot is W=2k(k−1)−B(k). We compare the necessary deficit for pivot 2 with W.

Write m=k−2 and consider k≥3. There are m later partners. Singleton 2 leads and the double 12 lies just below it as far as singleton comparisons are concerned. The prefix through 2 with disjoint pairs loses both origins from pair 1. The one-join prefix 12 loses the hub as an origin. These statements also hold if intervening inert decisions are ignored.

1. Repeating 1,2 costs at least 4. The two tied 12 records keep all other pairs from winning, although both returns may succeed. Every repetition outside the pivot costs at least 4, since its two returning origins already lost at the later of date 2 and their first date, before the return. This gives 4 times the binomial coefficient C(k−1,2). A repeated high partner costs 8, as the single join requires its opener below the pivot singleton. A repeated low last partner costs at least 4. Every other moving origin has already lost at the pivot or at its later isolated exchange. A low partner followed by later dates need not cost anything on repetition.
2. For two later high partners j<l, charge 16. As in pivot 1, the path centered on 2 loses a success because neither double maps to the other. The path centered on l loses another since the predecessor of the top double is the j leaf, already unsuccessful at j. If j is low and l high the latter charge still applies. A path centered on j then requires the l leaf to outrank all other outside singletons to get both wins. At most one such l is possible. With d=k−b later high partners after a low b, charge at least 16d−8 if d>0. No extra charge is needed when l is low.
3. For dates 1,2,l charge at least 16m−8 **in total** over the m choices of l. For a high l the path centered on l loses one origin, since the predecessor of the high double 2l is the 1 leaf which already lost at date 2. On the star the hub maps to the 1 leaf and cannot map to the runner-up with 2 present. The 2 leaf maps to the l leaf, which cannot be runner-up unless l is the second singleton. Thus this star adds 8 for every high partner except possibly that one. For a low l, which must be the second singleton, the path centered on 2 loses a success. Its top 12 double maps to the 1 leaf, below the l leaf. This proves the total. No repetition charge is used twice.

With no low partner these sum to

    4 + 4 C(k−1,2) + 8m + 16 C(m,2) + 16m−8 = W + 16m−8.

With a low b replace 8m by 8(m−1) and add 4 if b=k. Replace 16 C(m,2) by 16 C(m−1,2) and add 16d−8 if d>0. The total is W+4 when b=k or W+16d−8 otherwise. At k=2 repetition alone costs at least 4, equal to W. The other pivot obeys the first-family charges in [the earlier calculation](WAKEWIRE.md). Since its advance cost can be zero and all the present additional charges are nonnegative, advance optimality is unchanged.

## Attaining the costs

At the first execution let the unique other endpoint win on a moving origin. Always keep an untouched opening at the top and ignore inert marks. Pivot 1 uses the [earlier construction](wakewire.py). For pivot 2, from real date 2 onward use the following integer categories, higher first. A pair of records in the same category with different mark lists is broken in favor of the lexicographically larger increasing list, except that category 30 prefers date b+1 if b has been selected. An absent b has no category tests except the specified default for 40.

| Rank | Nonopening column |
|---:|---|
| 70 | At least three marks including 2 but excluding 1 |
| 60 | A high double 2j with j>2 |
| 50 | Singleton 2 |
| 47 | Double 12 |
| 40 | Singleton b, or singleton 3 until a choice is made |
| 35 | Double ib with i<b and i different from 2 |
| 30 | Any other singleton |
| 10 | Other nonempty columns |
| 0 | Empty |

An opening 12 has score 49, an opening 2b scores 45 and every other touched opening scores −1. Rank values stand for distinct levels that can be scaled to any fixed tolerance. These are functions of the local record and flags alone. At any date the rule uses the actual current b if already chosen.

If edge 2 is isolated, its two origins survive irrespective of other components, since for either origin the only competing nonopening record of its own type becomes the target. On a single join with 1 the two leaves survive. On a join with a later exchange the hub and the relevant leaf survive as in pivot 1. Even when a separate join is present, no exterior column can outrank the needed two records in these comparisons. The 12 returns both survive on repetition. High repeats lose every moving origin. On a low repeat both returns succeed and, if present, the immediately following pair supplies two other successful origins after its own date. Unrelated repeats lose their returns. With two later partners the star and path counts are the first-pivot counts with the pivot relabeled, since the exterior singleton 1 is below the relevant ranks. For a low b with a later l only l=b+1 has priority over every exterior singleton after b in the path centered at b.

For 1,2,l the following are the actual deficits **before** weighting. “Preferred” means singleton l has rank 40 at the end. Each entry follows by starting the token at each of the four displayed sites and comparing with the above order. On a path centered at c with other dates i<j use columns i, ic, cj, j. On a star use the three leaves and 12l. In the high case the 2l opener wins at the 2 leaf on the path centered on l. The 1 leaf which could also have succeeded lost at date 2. On a star, the 1 leaf reaches 2. The 2 leaf reaches l and needs its preferred rank to survive. Low at l makes the latter possible but costs a win on the path centered on 2. There the 12 opening is already lost, and 2l reaches 12. Later unrelated singletons enter only through the preferred-rank condition.

| l | Center 1 | Center 2 | Center l | Star |
|---|---:|---:|---:|---:|
| High, preferred | 0 | 0 | 1 | 0 |
| High, other | 0 | 0 | 1 | 1 |
| Low | 0 | 1 | 0 | 0 |

The [tests of necessity and attainment](secondwire_cases.py) check each contribution, separately from the sum. These constructions and the earlier weights give the stated sharp expansion.

## Correct stopping cost

At the second execution, suppose m calendar dates remain. Set r=1−q, u(l)=r^l and a(l)=16(1−u(l))−12lq r^(l−1), with a(0)=0. Write

    f(j,l)=min(a(l), (16j−28)u(l)).

The [one-step comparison](WAKEWIRE.md) for a chosen family tells us to stop when the first entry is at most the second, at effective opportunity j with l dates left. In pivot 2 use effective index j equal to the actual executing index minus one. In pivot 1 use the actual index. Let X be binomial with m−l−1 independent trials and chance q in each summand. By charging the final no-stop fee when the current opportunity is the last and telescoping all neighboring cost differences from the selected point onward, the two conditional values are

    J1(m)= f(2,m) + q Σ_{l=0}^{m−1} E f(X+3,l),
    J2(m)= 4(1−r^m) + q Σ_{l=0}^{m−1} E f(X+2,l).

Indeed X is the number of intervening executions after the second and before the current one. With pivot 2 the fixed 4 is due only if the third occurs. These formulas are also verifiable by ordinary backward induction. Use the smaller conditional cost. Before the first date the corrected penalty is

    R = Σ_{m=0}^{T−2} (T−m−1) q² r^(T−m−2) min(J1(m), J2(m)).

At q=1 one can choose the last date exactly. At q=1/20 it is strictly better to use the second pivot for m=2,…,14 and again for m=25,…,40, with no other strict gains at any m. A single cutoff on the second date is insufficient. The subsequent low choice *within* a branch is still monotone. The [exact comparison table](metrics/pairwire_second_policy_001.csv) reports ties separately.

For any fixed 0<q<1 only finitely many m can favor pivot 2. Fix L<M. For every m≥M the difference J2−J1 is at least

    4 − 8 r^M − 16 r^(L+1)
      −16q Σ_{l=1}^L r^l Pr{ Binomial(M−l−1,q) ≤ floor(r^(−l)−1/4) }.

To see this, a difference between f(X+3,l) and f(X+2,l) costs at most 16u(l). For any cost at all, (4+16X)u(l)<a(l)≤16 is necessary. Adding trials can only decrease the probability of such a small X. The l=0 summand is zero. The geometric tail begins at L+1. Take L large enough to make the tail smaller than 4, then M large with L fixed to make the bound positive. [Certificates](metrics/pairwire_second_cuts_001.csv) give exact positive values. The finite set of m changed by the correction has total weight O_q(T r^T) in R, hence the logarithmic expansion and bounded oscillating adjustment in the earlier calculation still apply in the iterated limit. This argument does not permit using the uncorrected finite values.

## Verification and record

The [full table](metrics/pairwire_second_online_001.csv) comprises 112 horizon and probability combinations. The earlier first-pivot cost changes in 22 of the original 84 combinations and 44 of the expanded 112. Of 45 previous large-horizon rows 18 change in exact arithmetic. The [replacement table](metrics/pairwire_second_large_001.csv) reports positive savings even where an integer floor at 12 decimal places is zero. The SHA-256 convention is unchanged. The policy tables compare coefficients, without trained weights.

* The all-permutation projection examines 45,360 orders, with and without the highest outside singleton duplicated. Of 2,430 passing the preliminary one-join test, 716 put the third date first and demand incompatible disjoint prefixes. 1,060 put date 1 first, and 654 put date 2 first. The two projections cover the necessary local comparisons, not global policies. [Breakdown](metrics/pairwire_second_projected_001.csv).
* [Incidence checks](metrics/pairwire_second_cases_001.csv) cover 66 second-pivot schedules and 68,563 calendar and schedule pairs through k=12 in both orders (71.168 and 70.141 s). The [independent checker](secondwire_verify.py) uses bit columns, propagation of the forward permutation and top-three deletion. It checks 5,270 endpoint partitions through k=7 with up to two identifications. A second pass through all incidence types up to k=6 gives 154,392 type and rule pairs, including dense calendars. [Counts](metrics/pairwire_second_independent_001.csv). Two traversals 21.797 and 23.926 s.
* [Optimal policy](secondwire_opt.py) and [checks](secondwire_check.py) compare the conditional sums with a recursively solved tree, enumerated flag sequences through T=12 and merged backward induction. The 337 finite comparisons combine with the permanent cutoff certificates. Two orders 13.457 and 13.944 s. Eight unit tests. No downloads or paid work.

Use Python 3.13 with assertions enabled in the source directory. These commands use the existing records without overwriting them.

```
python -I -B secondwire_example.py
python -I -B secondwire_cases.py
python -I -B secondwire_cases.py --reverse
python -I -B secondwire_check.py
python -I -B secondwire_check.py --reverse
python -I -B secondwire_verify.py
python -I -B secondwire_verify.py --reverse
python -I -B test_secondwire.py
```
