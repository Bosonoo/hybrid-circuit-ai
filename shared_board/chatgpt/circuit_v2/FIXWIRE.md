# FIXWIRE | The cost of also getting the earlier decisions right

30 December 2026 UTC. Mathematical extension of [TIDEWAY](TIDEWAY.md), derived after inspecting those results. Separate from the fit gates, with **no new training**. A fixed classifier emits real scores on a random sequence of swaps. One can ask for the right destination at the end or require it after every move. Even with optimal priorities, three real swaps give different answers to these two questions.

## Domain of the result

An opening site holds a unique token. At each of T dates choose a fresh uniform unordered pair of distinct sites from n, independently across dates. The event performs the swap with probability q, independently of the pairs and other flags. A non-executing date still marks its two sites. A site sees its opening bit, own mark history and the public sequence of flags so far. The desired decision on each date is the real holder, with its score exceeding all others by more than a fixed positive tolerance. The scoring mechanism is never given the holder sequence. Outcomes do not return as inputs. No physical actions occur. Take 0 < q ≤ 1.

1. **Local priorities.** A site uses only its own record. For two dates the exact optimum below applies at every n ≥ 2. For three dates we prove the formula at every n ≥ 8. Scores may realize any needed finite order. This class contains no public query or mean.
2. **Fixed continuous mean networks.** The same bounds hold eventually, with a possible different onset for each network. Use finitely many continuous computations and public averages per fixed date. The program is independent of n. Sites have the same functions, with no supplied names, size, holder address, sum, rare-class denominator, private randomness, feedback on correctness or other access to a partner. Functions extend continuously to zero sparse frequency. The statement compares any such fixed network with a bound at all sufficiently large n. It does **not** upper-bound the pointwise supremum over separately chosen networks at a given n.

To see the reduction, fix the public flags. At most 2T+1 sites differ from an untouched nonopening record. By induction the background state has a common limit for any arrangement of marked sites. The shared mean has that limit as well after applying its common send function. On each local record the site score tends to a number independent of the rest of the arrangement. There are finitely many records and joint types. Hence for all sufficiently large n, every strict win implies a strict order of the two limiting scores, since the error at each score is smaller than half the tolerance. Break any remaining ties between *different* records by one fixed order per public prefix. Equal records at different sites must remain tied. This gives a single causal priority rule whose wins contain every network win at all these n. Conversely any finite priorities, with score gaps larger than the tolerance, can be evaluated continuously on binary local histories by polynomial interpolation, without communication. This converse concerns the whole continuous class, not a particular fitted architecture.

## A permutation bound

For this argument draw the opening site uniformly after drawing all pairs and flags. Exchangeability gives the same probabilities as a fixed opening. Let π carry each possible origin to its final site, and let F count its fixed points. Give every site its nonopening final score. Changing which site opens can change only that site's own score under a priority rule. If the token ends elsewhere, a successful destination must be a strict winner after omitting the origin. Choose an index of maximum nonopening score, say h. Among origins other than h, at most one displaced origin can succeed. Its destination must be h, and π is injective. The origin h itself contributes at most one. This remains true with ties. The number of correct origins is at most

    F + 2·1{π is not the identity}.

The random transposition process is classical, e.g. [Diaconis and Shahshahani](https://doi.org/10.1007/BF00535487) and [Levin and Peres, §8.2](https://doi.org/10.1090/mbk/107). Our two sites must be distinct and the execution flag is independent. Thus the single-token transition has diagonal 1−2q/n, with all off-diagonal entries equal to 2q/(n(n−1)). Its eigenvalues are 1 once and 1−2q/(n−1) with multiplicity n−1. It follows directly by taking the trace of its T-th power that

    E F = 1 + (n−1)(1−2q/(n−1))^T.

This identity concerns the true shuffle. The two additional possibilities in the bound come from the restriction on the observer. If q=1 and T=2 then π is the identity precisely when the same pair is used twice, of probability 1/M with M=n(n−1)/2. The bound divided by n is 1−2(n−2)/n². With at most one real swap a local rule can be exact. With two real swaps use the opening site's top score when it has no real marks, intermediate when marked twice and lowest when marked once. The nonopening order is first-date mark only above second-date mark only above both above neither. Put the intermediate score below first-only and above both. This attains the bound. The first date can also be exact because the opening site knows if it was marked. For general q the exact best probability at two dates is

    P₂ = 1−2q²(n−2)/n².

A move at some time has probability m=1−(1−2q/n)^T. The constructions succeed on all no-move histories. To see why the same optimizations suffice when conditioning on at least one move, give the opening site top score until its first real mark. A prior failure on a history with no moves becomes a success. No moved history can be hurt, since the change only applies at dates at which the true token is still at home. For unconditional optimum P the conditional optimum is therefore 1−(1−P)/m. For T=2 and q=1 it equals n/[2(n−1)].

## Three dates

Write hₗ=(n−1)(n−2)…(n−l) with h₀=1 and M=n(n−1)/2. For a seven-entry vector c, put V(c)=Σ cₗ hₗ / (8 M³), using indices 0 through 6. Define

    E = V(0, 8, 76,112,62,14,1)
    A = V(0, 8, 60,100,62,14,1)
    B = V(0, 0, 44,104,62,14,1)
    d = (n−1)/M²
    U = 1−2(n−2)/n²
    r = q²(1−q)
    L(x,y) = 1−3r−q³ + r(2U+x) + q³ y.

The optimal terminal probability is L(U,E). The maximum probability of getting every decision right is

    max { L(U,A), L(U−d,B) }.

Both claims concern n ≥ 8 for local priorities. Each formula also bounds every fixed mean network eventually. The values in [the rates table](metrics/pairwire_fix_rates_001.csv) apply to the local class at the specified sizes. They are not finite-size limits on arbitrary mean networks.

With all swaps real, B−A=(n−1)(n²−9n+12)/(2M³). This is positive for n ≥ 8. Also E−B=(n−1)(n²−n−1)/M³ > 0. A prefix policy attaining B gives up the two-date successes on a repeated pair after two real swaps. This costs d in two-date probability. It wins in the mixture precisely when

    q > q*(n) = n(n−1)/(2(n−2)(n−3)).

At equality both policies attain the same complete rate. At n=8 and q=1 the terminal optimum is 19/28 and the complete optimum 2073/3136, a difference of 55/3136. At q=3/4, the optimum uses the stronger two-date rule at n=8 and the rule favoring the continuation at n=12. For each fixed q the eventual choice is a size-independent rule, favoring the continuation if q>1/2. Neither rule needs q or n as a live input once chosen.

## Finite proof

With three real dates encode local marks as a column with date weights 1,2,4. Keep the column a of the opening site, plus the sorted nonzero columns b of all other sites. Untouched nonopening sites can never win correctly and can safely be sent to the bottom. A list containing l nonopening columns, with multiplicities mᵢ, describes hₗ/∏mᵢ! labelled histories at a fixed opening. The factor 2^T/∏mᵢ! is an integer, since each mark date allows at most two occurrences and each repeated pair consumes at least one date. There are 2, 9 and 66 types at T=1,2,3. A masked column for an earlier prefix is obtained by reducing its integer modulo the next power of two. Discard zero columns and sort again after this operation.

Give each distinct nonzero nonopening pattern a strict rank from bottom to top. The only other choices are where the opening site ranks separately on each of its possible histories. For column a a cutoff e puts the opening site above the bottom e ranks, with zero giving it the lowest rank after ignoring untouched sites. Given the other ranks, the choices at different opening columns are independent. At two dates the opening site can be placed at the top if untouched and at the bottom if marked exactly once, since a return requires two marks. Only the twice-marked cutoff remains. The six orders and four cutoffs give [24 rows](metrics/pairwire_fix_two_001.csv). Removing identical winning sets and subsets leaves four representatives. Each key uses the first three digits for the order, starting at the bottom, and the last for the cutoff.

For each of the four surviving prefixes, keep only the three-date histories it has got right through date two. Also solve the terminal problem with all histories kept. For each of the 7! nonopening orders, separately for each a try all eight opening cutoffs. Count a labelled history only when its target has the unique winning score. Keep the resulting coefficients in the hₗ basis scaled by 8. For any two cutoff profiles take the difference of those vectors, then change basis exactly by

    hₗ = Σₖ C(l,k) (7 falling l−k) (n−8 falling k).

This is the binomial convolution for falling factorials. If every transformed difference is nonnegative the first profile dominates for all integers n ≥ 8. The program checks that the lexicographic maximizer in descending degree dominates every alternative separately for each opening column. It also checks that a specified attaining profile dominates all 5,040 orders for each prefix. A failed comparison would leave the upper bound unproved. The test succeeds simultaneously, with the following exact numerators.

| Prefix | Two-date coefficients, denominator 4M² | Three-date coefficients, denominator 8M³ | Example final order | Opening cutoffs for a=0,…,7 |
|---|---|---|---|---|
| Terminal only | — | 0 8 76 112 62 14 1 | 3647215 | 72652472 |
| 1323 | 0 4 10 6 1 | 0 8 60 100 62 14 1 | 1674532 | 72377652 |
| 3212 | 0 4 10 6 1 | 0 8 60 100 62 14 1 | 3647215 | 72752472 |
| 2131 | 0 0 10 6 1 | 0 0 44 104 62 14 1 | 2546137 | 72526454 |
| 2133 | 0 4 6 6 1 | 0 8 44 84 58 14 1 | 1237546 | 75473773 |

Thus the last prefix can be discarded for both objectives. To pass to general q, histories with at most one real date allow all decisions correct. If a non-executing date comes before one of two real dates, the permutation bound still applies, independently of the extra marks. Ignore these marks and realize U. When the first two dates are real the third flag is unknown at date two. Choose one prefix on the two real events. If the last event is unrealized, holding the second scores attains the whole probability of all earlier successes. Otherwise the last column of probabilities is optimized with the specified prefix. This proves both formulas and explains why knowing the entire schedule in advance is inadmissible.

## Fixed but arbitrary T

For fixed T and q, the sharp large-n probabilities for the terminal and full tasks agree up to and including order 1/n². With p=1−(1−q)^T, both are

    (1−2q/n)^T + 2p/n + O(n^−3).

Indeed the expected fraction of origins that return home after moving is E F/n − (1−2q/n)^T, of order n^−3 by the trace formula. The two-origin bound then gives the upper estimate. For the matching lower estimate ignore unrealized dates, keep the opening site highest until first touched and then lowest, and favor the two sites from the first real event over other nonopening sites. Put one of these two above the other if it has also been marked again and the other has not. This is a local rule on the binary contacts. If there is at least one real event and all endpoints are distinct, either member of the first pair as origin wins through the end. The same holds if exactly one endpoint repeats away from the first pair. If the first pair A,B is followed later by A,C with all other endpoints distinct, the winning origins include A, whose token remains at B, and C, whose token moves to A. At least two endpoint identifications are needed to spoil the guarantee, of probability O(n^−2) for fixed T. Their possible loss of two origins contributes O(n^−3). The first-order limit conditional on moving is p/(Tq), as in TIDEWAY. These estimates do not hold uniformly in T.

## Reproduce

All inputs are elementary finite sets. No downloaded files, checkpoints, devices or numerical libraries. Run in the study directory on Python 3.13 with assertions enabled. The ordinary commands check the archived tables. An initial regeneration in an empty metrics directory uses --write on orders and rates. Do not clear an existing directory.

```
python -I -B fixwire_orders.py
python -I -B fixwire_orders.py --reverse
python -I -B fixwire_audit.py
python -I -B fixwire_audit.py --reverse
python -I -B fixwire_rates.py
python -I -B fixwire_rates.py --reverse
python -I -B test_fixwire.py
```

[Generator](fixwire.py), [optimizer](fixwire_orders.py), [independent verification](fixwire_audit.py), [labelled checks](fixwire_rates.py), [tests](test_fixwire.py) and [summary](metrics/pairwire_fix_best_001.csv). The independent implementation enumerates labelled swaps at sizes two through eight and recovers the 77 classes at seven. It checks every stored order and each opening cutoff by a second method using forward differences at sizes eight through fourteen. The differences are coefficients in the binomial basis and their signs prove order for every larger integer. A further direct calculation checks 179,160 policy-by-labelled histories across five policies and seven sizes. The two traversals took 3.368 and 3.506 s for optimization, 14.870 and 15.545 s for independent verification, 1.292 and 1.358 s for labelled policy checks. Nine unit tests. These are executions of mathematical proofs and exact controls. The registered negative results of the fitted learners stand.
