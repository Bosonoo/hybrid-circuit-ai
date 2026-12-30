# WAKEWIRE | The first correction that distinguishes the last answer from the whole history

> **Correction, 30 December 2026 UTC.** The assertion of optimality among **all** causal policies in this version is false. The proof below omits an admissible second-exchange priority. The stopping calculation and the associated numerical tables describe the policy family that keeps the first executing date highest among singleton marks. They cannot certify unrestricted optimality. The [corrected two-pivot theorem and tables](SECONDWIRE.md) supersede that claim. See also the [uniform error bound](SHOALWIRE.md). We preserve the argument and outputs so the error can be reproduced. No fitted scores or FIXWIRE finite cases are changed.

## Counterexample to mandatory first priority

When exchanges are disjoint, the two origins of a later pair can both succeed up to the time of that exchange. Neither has yet moved. Requiring all earlier answers to be correct therefore does not force s=1 at every prefix as asserted under “Complete lower bound on the deficit”. At two dates the prefix 1323 in FIXWIRE already provides an example.

Take T=4 and q=1/5. Retain the original stopping policy unless the first two dates both execute. In this latter case there are two more calendar dates. In the first-priority family, selecting the second execution as low costs 52/25 in conditional expectation. If we wait, the penalty just from neither remaining event executing is 64/25. The first option is better. Instead, keep the second singleton highest starting at this prefix. Choose a low partner at the third execution if one occurs. The [alternative ranking](secondwire.py) depends only on local marks and public flags. On the three possible final execution counts 2, 3, 4 its excess costs over the stated advance-flag coefficient are 0, 4, 8. It succeeds for two moving origins on every pattern with fewer than two endpoint identifications. The weighted loss from the patterns with two identifications therefore gives a conditional cost of 40/25. The probability of entering this branch is 1/25. Thus the improvement is 12/625 in the third-order coefficient. The overall cost falls from 84/625 to 72/625 and C increases from −172/625 to −160/625.

Run `python -I -B secondwire_example.py` with assertions enabled. The [calculation](secondwire_example.py) uses exact rational arithmetic and the original incidence types. This example alone is sufficient to reject the earlier upper bound. It does not certify an optimum.

## Historical argument and results

30 December 2026 UTC. This is a mathematical continuation of [FIXWIRE](FIXWIRE.md). A third-order term for **any fixed number of dates** can be evaluated by an optimal stopping rule. No new fit. The [TIDEWAY](TIDEWAY.md) results, including failed tests, are unchanged. All probabilities here are theoretical optima for local scores. They are not measurements of a neural network.

## Result

An origin starts with a single token. Each of T dates picks an independent uniform unordered pair from n sites, with distinct endpoints. The pair is always marked and executes a swap with independent probability q, 0 < q ≤ 1. Every site knows its own marks, its initial bit and the past and current execution flags. It scores itself, without seeing any other site or any previous winners. The functions are identical across sites. Each correct decision needs a unique lead above the fixed positive tolerance. Use arbitrary priorities on local records. The complete objective requires the true site after **every** date. The terminal objective requires it only at T. Ties fail. The opening bit itself permits a correct initial score.

For a fixed T and q, write p = 1−(1−q)^T. Let K be the number of executing dates. The optimal probabilities both have the expansion

    P = (1−2q/n)^T + 2p/n + C/n³ + O(1/n⁴).

Each term includes the full contribution of the probability of no move in the first summand. In particular this is not a claim that the ordinary quadratic coefficient is zero. The following coefficients are additional to that no-move term. Put A(k)=B(k)=0 when k≤2. For k≥3 put

    A(k)= 2(k−1)(4−k),      B(k)= −4(k−2)(2k−5).

* Terminal. C = E A(K).
* Complete with all execution flags announced at the start. C = E B(K).
* Complete with ordinary causal flags. C = E B(K) − R, where R is the minimum expected cost in the stopping problem below.

Conditioning on at least one move divides the increment over the no-move term by 1−(1−2q/n)^T. The denominator uses execution **at the token**, not just any active exchange. The limiting conditional optimum is p/(Tq). The third-order terms affect conditional accuracy already at order 1/n².

At T=3, q=1 the coefficients A and B are 4 and −4. At T=3, q=1/2 the coefficients for terminal, advance flags and ordinary complete scoring are 1/2, −1/2 and −1. They agree with the expansions of the finite formulas in FIXWIRE. At T=4, q=1 they are 0, −24 and −24. [More exact values](metrics/pairwire_wake_online_001.csv).

As in FIXWIRE, these expansions bound fixed continuous finite mean networks eventually, individually and with their own onset, at fixed tolerance. Indeed their successful comparisons are eventually a subset of one fixed collection of local priorities. The matching priority rules use only discrete local histories and public flags, so can be implemented with fixed continuous maps on a finite set. This concerns the full class of such functions. Nothing here limits the accuracy at one particular size of a network chosen separately for that size. The error term is for fixed T and q.

## The stopping calculation

One may select at most one executing date, eligible starting with the second. Selection is irrevocable and optional. Index only the executing dates, from 1 to k. The decision is made on the date, before learning further flags. The costs are in units of the third-order coefficient.

* Zero for k≤1 or selecting exactly the last execution.
* 16(k−j)−12 for selecting j<k.
* 4+16(k−2) for selecting none when k≥2.

At the j-th execution with m calendar dates left let u=(1−q)^m and v=mq(1−q)^(m−1), with v=0 for m=0. For two consecutive eligible opportunities, selecting now instead of waiting to select the very next one changes cost by −(16j−28) if no more executions occur, by 4 if exactly one more occurs, and by 16 otherwise. Hence select now if

    16(1−u) − 12v − (16j−28)u ≤ 0.

The left side is nondecreasing in m by adding Bernoulli trials to the comparison, and nonincreasing in j. Once true, this test remains true at every subsequent eligible opportunity. Backward induction proves optimality. If it fails, even waiting just once improves expected cost. If it holds, an optimal continuation at the next execution will select there and waiting cannot help. Equality permits either. This argument is an instance of the monotone one-stage look-ahead method, e.g. [Ferguson, chapter 5](https://www.math.ucla.edu/~tom/Stopping/sr5.pdf). The last-success problem has a long history, including [Bruss](https://doi.org/10.1214/aop/1019160340), [Tamaki](https://doi.org/10.1017/S0021900200007051) and [Grau Ribas](https://doi.org/10.1016/j.spl.2019.108591). The claim here concerns how an exchange problem produces this particular objective. There is no claim of a new general stopping method.

## Why only a few patterns matter

Fix a flag sequence with k real swaps, using numbered real dates for the remainder of the proof. Vary the origin uniformly after drawing the pairs. This has the same success probability as fixing the origin, by symmetry. Keep the origin highest up to its first real mark, which can only help. For the resulting permutation let f be the number of sites that were touched by real events and returned to themselves. Let S be the number of origins which moved at least once and satisfy the desired test. From the [permutation bound](FIXWIRE.md) one has S≤2+f for k≥1. For k=0 there can be no movement. Put D=2+f−S for k≥1. The exact identity before optimizing is

    P = (1−2q/n)^T + (2p + E f − E D)/n,

where D=0 at k=0. It uses the fact that the token stays at home until its first moving mark and every no-movement history is correct. Since the origin always moves at its first such mark, this event is unambiguous.

View the 2k endpoints in their chronological slots, with independent random orientation inside each pair. A pattern with d identifications has 2k−d distinct endpoints and probability

    (n falling 2k−d) / (n(n−1))^k = n^(−d) + O(n^(−d−1))

per partition of the slots. No identification within a date is admissible. Three or more identifications cost O(n^−3) in expectation for bounded D. There are finitely many patterns for each T. Two identifications allow exactly these cases, with the indicated number of oriented partitions at specified dates.

| Pattern | Multiplicity |
|---|---:|
| A repeated pair on two dates | 2 |
| A common site on three dates, with three different leaves | 8 |
| A three-edge path with specified middle edge | 8 |
| Two disjoint pairs of dates each joined at one site | 16 |

Only the repeated pair returns any moved sites among these or simpler patterns. It returns two. Thus E[f given k]=2k(k−1)/n² + O(n^−3). To calculate C, subtract the minimum expected value of the weighted deficits D on the table from this coefficient.

In an upper bound we may restrict attention to cases with the marks at non-executing dates all on other distinct sites. Conditional on a real pattern their complement has probability O(1/n). The bound on S is universal, so omitted deficits only favor the upper bound. In the matching construction ignore inert marks completely. Because priorities on finite histories form a finite family and the constructions achieve D=0 on every pattern with d<2, an asymptotically optimal policy must do so too, on every positive-probability flag schedule and these distinct inert marks. Otherwise the loss appears at an earlier order. The argument also works after dropping competitors with only inert marks. Their removal cannot hurt any success on a moving origin. It does not disclose future flags.

## Constraints on the ranks

A nonopening singleton i is a site marked just on date i. A double ij is marked at both specified dates only. As always, one can break ties between distinct record types in a fixed order, but identical types remain tied. Opening scores are chosen separately for each column of marks. Label the top singleton s and the second b in descending priority.

When nonopening scores have a unique highest site x, two successful displaced origins require both its predecessor under the permutation and x itself to win. In particular x must go to the unique second site. This follows by omitting the origin from the nonopening competition. In a tied top pair a displaced winner must open at one of those two sites and finish at the other. Both observations still require checking the opening score.

With all edges disjoint exactly the two origins in pair s must succeed. With one overlap, say the common site H on dates i<j with leaves X and Y, the permutation sends H to X, X to Y and Y to H. For two displaced successes, comparison in this three-cycle forces the following classification.

1. If s=j, the double must be below singleton s but above every other singleton. Call this **middle**.
2. If s=i, the double may be above s (**high**). The opener on this double must score below s because H must win at X. Alternatively j must be b and the double must be below b (**low**). A low double can occur for at most one partner.
3. If the overlap is outside s its double must be below s. A higher double could not get past the tied copies of s after omitting its own site.

These are necessary, not sufficient, conditions. A repeated s and j with a high double loses all four available units of D, contributing 8 after multiplying by two. The two equal high scores block displaced wins, and the opening double below s cannot return. A middle double blocks displaced wins but may allow returns, contributing at least 4.

## Terminal lower bound on the deficit

Let a be the number of dates earlier than s, c the number later, h the number of later high partners. Then a+c=k−1 and h≥c−1. We prove that for k≥3 the weighted deficit is at least

    8 [ h + C(a,2) + C(h,2) + ac ] ≥ 4(k−1)(k−2).

Here C(·,2) is a binomial coefficient. Charge 8 for each high repetition. With two earlier dates, or two later high dates, take the three-edge path centered on s. The two doubles outrank all remaining singletons. Neither maps to the other, so one displaced origin must be lost. Each such path contributes 8.

For each i<s<j charge another 8 as follows.

* If j is a high partner and j differs from b, use the three-leaf star. The leaves correspond to i,s,j in that order. A top hub maps to the i leaf, below s. A top s leaf maps to the j leaf, below b. In either case the top cannot go to the runner-up.
* If j is low, it equals b. Use the path centered at s. Its top is the middle double {i,s}, and the runner-up is the j leaf. The double maps to the i leaf.
* If j=b is high, use the 4 from the repeated pair at i and s. This can occur for only one j per i. On the path centered at i, singleton s leads, and the double ij is its predecessor. Two successes require the opening ij score below s. But on a repeated ij, the two returns need this same opening score above s. Either the path costs 8 or the repeated ij costs at least 4. Use just 4 in addition to the previous 4.

The charges use distinct patterns. Substitute the smallest possible h to get the second inequality. For k=2 a repeated pair has the identity permutation. The residual cost is at least 4, attained by the low case. This accounts for the separate k=2 convention.

## Complete lower bound on the deficit

Now s must be the first real date at every real prefix since disjoint pairs preserve only those same two origins through all dates. On a single overlap 1,j the high choice keeps H and the j leaf. The low choice keeps H and the first leaf. Changing that choice later loses a success on this one-overlap calendar. Consequently declaring the low partner is irrevocable. It is made at date j using the flag prefix, irrespective of which concrete histories occur. Future flags are unavailable in the causal calculation. With advance flags the same argument still requires the choice to be consistent within the schedule.

For k≥3 the high repetitions cost 8 each. Each pair of dates outside the first costs at least 4 on repetition, because both returning origins already failed on the first occurrence when the first pair was disjoint. Repeating 1 and a low last date costs at least 4. Neither origin of an intervening isolated pair survived the prefix ending on its own date.

For 1<j<l with both partners high, charge 16. The path centered on 1 loses a displaced winner as before. On the path centered on l, the double 1l is highest. Its predecessor, the j leaf, had already failed because j and 1 were disjoint at j. Thus this path costs at least 8 too. The second charge also applies if j is low and l high. In that case the path centered on j has the 1 leaf highest. It maps to the l leaf. Two wins require that l outranks every remaining singleton outside 1,j. At most one later l has this privilege. There are no further charges required when l is the low partner.

Summing when the low partner is the last real date gives

    8(k−2) + 4 + 4 C(k−1,2) + 16 C(k−2,2).

This is 2k(k−1)−B(k). If low was chosen at j<k the saving of 4 on a repetition is outweighed by at least 8+16(k−j−1) from later partners. If no choice is made, the excess over choosing last is 4+16(k−2). For k=2 a low costs 4 and a high costs 8. Thus the exact list of additional costs in the stopping calculation is necessary.

## Attaining the charges

Use s=1. For terminal scoring choose the last real partner as low if one exists. For complete scoring select the low real date b as described above. Omit every category mentioning b until selected. Ignore the inert marks. Use the following nonopening priorities, listed from high to low.

1. A triple involving 1.
2. Any high double 1j.
3. The singleton 1.
4. The singleton b.
5. A double ib for 1<i<b.
6. Other singletons with b+1 preferred if present.
7. Remaining nonempty columns, including the low double.
8. Empty columns.

Break residual ties between different columns by comparing their increasing lists of dates lexicographically, preferring the larger. For an opening column, an untouched site is highest. An opening low double goes just below singleton 1 and above b. For the terminal calculation only, an opening double not involving 1 goes just above singleton 1 and below all high doubles. Every other touched opening goes to the bottom. These rules can be applied at every prefix.

Here is one way to check attainment independently of k. If date 1 is isolated, both its origins continue successfully. An unrelated repeated pair also contributes its two returns in the terminal calculation. For a single overlap involving date 1, the hub and the later leaf win if high, or the hub and the first leaf if low. A further independent overlap does not change this. On a high repeated pair no moving origins succeed. On a low repeated pair the returns succeed, and the highest remaining singleton pair supplies two additional wins if there is one, except for complete scoring with no later date. In complete scoring with a later date, b+1 has priority and both its origins remained untouched through b.

The star on 1,j,l allows the hub origin, whose token stays at the first leaf, and the l leaf origin, whose token ends at the hub. For the three paths the table gives all deficits in numbers of origins before multiplying by 8.

| Partners, 1<j<l | Middle edge 1 | Middle edge j | Middle edge l |
|---|---:|---:|---:|
| High, high, terminal | 1 | 0 | 0 |
| High, high, complete | 1 | 0 | 1 |
| High, low, either | 0 | 0 | 0 |
| Low, high, complete | 0 | 0 if l=j+1 else 1 | 1 |

To verify the table, for the chosen middle edge c write the path as a list of columns (i, ic, ch, h), where i<h are the other two dates. Start the token at each of the four positions and execute the three swaps in time order. The only exterior tests use singleton pairs. They can matter to the count when j is low, c=j and l does not have the preferred position after j. In that case an exterior singleton outranks l. For example if c=l and both are high, the origin at 1l ends on the 1 leaf and wins. The origin at the j leaf ends at 1l and wins only in terminal scoring, since the token after j was at jl and a nonopening pair from date 1 outranked it. This gives the extra loss for complete scoring. [The checker](wakewire_opt.py) tests the stated count separately for each type. Extending k adds only the indicated outside singleton comparisons. Thus this finite verification gives the matching coefficients for arbitrary fixed T.

## Checks

* [Endpoint types and rule](wakewire.py), [optimization](wakewire_opt.py) and [calculation](wakewire_check.py). The 90 [coefficient checks](metrics/pairwire_wake_rules_001.csv) through k=12 inspect 83,173 combinations of patterns and policies. At 84 choices of horizon and q we compared exact rational backward induction to the rule. Through T=12 we also enumerated 49,140 weighted flag strings counting the six q values separately, as well as a tree with no state merging. [Cutoffs](metrics/pairwire_wake_policies_001.csv). The two traversals took 39.425 and 40.474 s on a local CPU.
* [Local order checks](wakewire_proof.py) cover 7! and 8! nonopening orders on three dates, with and without an extra disjoint singleton pair, the latter represented by a tied pair of records. Of 45,360 orders, 2,430 in [21 groups](metrics/pairwire_wake_orders_001.csv) satisfy the projected preliminary cases and are retained for the obstruction checks (1.638 and 1.589 s). The highest singleton is required to be among the three distinguished dates. Each check omits the opening site from competing scores and tests necessary conditions only.
* An [independent representation](wakewire_verify.py) grows a partition of the endpoint slots directly. It tests another encoding of the attaining rankings, tracing every possible origin for 5,270 endpoint partitions with two or fewer identifications through k=7. A forward calculation checks the tabulated stopping costs against the backward calculation. 9.527 and 9.337 s. Nine [unit tests](test_wakewire.py). The larger mathematical statements use the pattern arguments above. The finite runs alone do not establish the general results.

Execute in the project directory with Python 3.13, assertions enabled. No checkpoints or external libraries. The scripts default to reading and checking the archived tables. Raw inputs are elementary constructions. No paid resources.

```
python -I -B wakewire_check.py
python -I -B wakewire_check.py --reverse
python -I -B wakewire_proof.py
python -I -B wakewire_proof.py --reverse
python -I -B wakewire_verify.py
python -I -B wakewire_verify.py --reverse
python -I -B test_wakewire.py
```

## A separate large-horizon consequence for the coefficient

After taking the population expansion at each fixed horizon, the coefficient penalty R can itself be evaluated as T grows. This iterated limit says nothing about the remainder in a joint limit. Assume fixed 0<q<1, write r=1−q and set

    a(m) = 16(1−r^m) − 12 m q r^(m−1), with a(0)=0,
    b(j) = 16j−28.
    R = q sum over m=0,...,T−1 E[1{J≥2} min(a(m), b(J) r^m)],
    J distributed as 1 + Binomial(T−m−1,q).

For each realized sequence with k≥2 charge b(k) as a baseline. If a low option is ever taken, add the differences between selecting here and selecting next at that and every later execution, including the negative charge −b(k) on the last one. This telescopes to the cost of the actual choice. The baseline can be charged at each eligible execution only if it is the last. Given the flag prefix, its expectation there is b(j)r^m. The expected additional difference, if already committed by that date, is a(m)−b(j)r^m. Since the commit condition stays true, taking the smaller expectation at **every** opportunity is simultaneously possible. This gives the displayed formula and a direct proof of optimality.

Let h be the largest integer for which q T r^h ≥ 1. For T sufficiently large,

    R = 16q(h+1) + 16 q T r^(h+1) − 28 + O_q(T^(−1/2)).

To see this, for m<h−c with a fixed large c, J≥qT/2 except with probability O_q(1/T), by its variance and m=O_q(log T). On that event both b(J) r^m and 16qT r^m exceed 16. Thus substituting min(a(m),16qT r^m) costs O_q(log T/T) on this part. On the rest the error at each term is bounded by a constant times (sqrt(T)+m+1)r^m, using the mean absolute deviation of J. One can use max(0,b(J)) to cover J=1. Sum to obtain O_q(1/sqrt(T)). Extend the new sum to infinity at exponentially small cost. Replacing a(m) by 16 adds q times the sum of 16−a(m) for m≤h and at most its tail after h. The full correction is 28, with omitted tail O_q(log T/T). Summing the resulting constant part and geometric tail proves the expression. The bounded adjustment to the logarithmic term depends on the fractional part of log(qT)/log(1/r).

See [exact arithmetic](wakewire_tail.py) and [recorded comparisons](metrics/pairwire_wake_large_001.csv). The reported integer parts are floors at one trillion units. Each exact finite value uses the flag law without simulating the original exchanges. The approximation column is evaluated as a rational number using the integer threshold h. It does not rely on floating-point logarithms.

The direct sum reproduced all 70 prior nondegenerate exact penalties. The q=1 comparisons have zero penalty identically. The extra grid takes q equal to 1/10, 1/4, 1/2, 3/4 and 9/10, each at powers of two from 16 to 4,096. With q=1/2 and T=4,096 the exact value begins 75.966651516688, compared with 76 from the expansion. These are corrections to a coefficient, not probabilities or counts of decisions. No network has been run at that horizon. Both orders reproduced the rows including the SHA-256 of the exact numerator and denominator in lowercase hexadecimal, separated by a slash (2.490 and 2.954 s).

```
python -I -B wakewire_tail.py
python -I -B wakewire_tail.py --reverse
```
