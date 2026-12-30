# KEELWIRE | The sparse limit after disjointness fails

30 December 2026 UTC. A mathematical extension of [SECONDWIRE](SECONDWIRE.md)
and [SHOALWIRE](SHOALWIRE.md). It allows many collisions among the pairs outside
the ones used in the proof. This is a theorem for local scores. Its scope for
mean networks is given at the end. No change to any fit, stopping rule, or
earlier assessment.

## Claims

Keep the [FIXWIRE](FIXWIRE.md) model, with arbitrary public flag law independent
of the independent uniform unordered pairs. Let T≥1 count calendar dates, K
count executed exchanges, and p=Pr(K>0). Even on an inert date the sampled
pair receives marks. The location chosen by comparing the scores is never
fed back. Score ties fail. Require any fixed positive gap. Priorities on
different records can be spaced to meet it. Use the coefficient C of the
corrected two-pivot theorem for the corresponding objective, including the
minimization on the actual flag tree for causal scoring. Set

    H = E[(1−2/n)^K] + 2p/n + C/n³.

For n≥512T, the optimal local probability P of terminal success, success
throughout with advance flags, or success throughout with causal flags satisfies

    H − 1024 T³/n⁴ ≤ P ≤ H + 4096 T³/n⁴.                           (1)

Constants are conservative. Keep the earlier bounds where better. In particular,
the result (P_terminal − P_complete) n³/T² → 6q² for fixed independent execution
probability q>0 now holds for T growing with **T=o(n)**. This includes horizons
on which the probability of disjoint pairs goes to zero. To resolve the
logarithmic cost of causal flags in this way it suffices that T³/n=o(log T).

A separate question asks what happens if a particular exchange must lead.
Suppose all k=T exchanges execute. A singleton i is a nonopening record
marked just at i. Fix the highest final singleton s and optimize the probability
P[s] of success throughout. This prescribes only the order of these *potential*
columns, even on histories where s has no singleton. Use distinct ranks on
distinct nonempty columns. Put m=(s−2)₊. For s≥3 the additional cost is

    P_complete − P[s] = 4m/n² + O(mk/n³ + k³/n⁴).                  (2)

Here P_complete is the unrestricted optimum, q=1. For s=1 the same best
coefficient B(k) as before is attainable. For s=2 the best coefficient becomes
B(k)−4 if k≥3, with zero change at k=2. Those statements have error O(k³/n⁴)
in probability. For k→∞, k=o(n), and m n/k²→a<∞,

    (P[s] − (1−2/n)^k − 2/n) n³/k² → −8 − 4a.

Thus matching the first nontrivial correction requires m=o(k²/n). With
√n≪k≪n, a leading date tending to infinity can still meet this standard.

## Start with the permutation

Fix one flag path with k executions, k≥2, and relabel the executing dates
1,…,k. The cases k=0,1 allow perfect local performance. Write e=T/n. Extend
any rule to keep an opening site highest and a nonopening site lowest until
their respective first real marks, taking the nonopening level below all
touched scores. This can only help. Break ties between different records,
keeping the same priority for identical ones. All these changes use public
and local observations alone.

For an upper bound, in complete scoring omit every inert-date *comparison*
but still allow all marks as information. Use the score at exchange k for
the last comparison. With terminal scoring alone use the actual final date.
A column means the full local marks up to the indicated comparison. In
talking about singletons, doubles, etc. below, marks at inert dates are zero
unless specified otherwise.

For each realized pair list, vary the opening site over all n choices. Write
S for the number of origins which move and pass the required comparisons,
f for the number that move but finally return to themselves. If a site
has a real mark it necessarily moves when made the origin, on its first such
mark. Write

    D = 2 + f − S = D_dis + D_ret,       δ = E D.

D_dis is two minus the number of successful displaced origins. D_ret counts
the failed returning origins. Both are nonnegative by the permutation bound.
In particular, if the unique highest nonopening site is x, two displaced
successes require x to move to the unique runner-up, and the predecessor of
x to succeed at x. On tied highest copies both winners must start among those
copies. We will use these necessary conditions at prefixes too.

## Why a high off-pivot score is rare

Let s be the highest singleton at the last comparison. Consider all nonopening
columns ranked above it that do not contain s. Such a column includes at least
one execution, and at least two marks including any inert marks. In the next
argument the calendar ends at the scoring date, of length t≤T. The expected
number of sites with column A is

    μ(A) = n (2/n)^|A| (1−2/n)^(t−|A|) ≤ 4/n.

For distinct sites the ratio of the joint probability of any two exact columns
to the product of their single-site probabilities is at most
(n/(n−1))^t < 2. On a date with one of the two marked, the ratio is n/(n−1).
With both or neither marked it is at most one. This proves the claim by
independence over dates, including for two equal columns.

Assume δ<1/32. Take an upper segment of these off-pivot columns of total
expected count z≤1/4. Its probability of occurrence is at least z−z² by
two-term inclusion and exclusion. Conditional on a particular site having
one such column, the chance that the s pair fails to be isolated through
the scoring date is at most 4T/(n−1). The chance that the partner at the
site's first execution has any further or earlier mark is at most 2T/(n−1).
These estimates follow by exposing that column first and using independent
dates on the other n−1 sites.

Except for occurrences costing at most 6Tz/(n−1) in probability, the highest
site is in the segment, the s pair is isolated and the highest site sends
its token to a singleton strictly below the s pair. Indeed any column above
s present then omits s. The first partner's isolation also rules out another
copy at the top. Two displaced wins are impossible, so δ≥z/2. If the total
mass were at least 1/8 one could stop the descending segment just at that
level with overshoot at most 4/n. This contradicts δ<1/32. Hence the
**whole mass above s and omitting s is at most 2δ**.

In particular the number J of real doubles outside s above it is ≤nδ, since
each has expected count ≥2/n. When the s pair is isolated the probability,
before conditioning, of an outsider above it or of either of its two
origin choices failing is at most 3δ. Without an outsider above the tied
pair, both of its origins must win to avoid a displaced loss.

## Keep the outside fixed

Reserve a block of r≤5 specified real dates including s. Draw *all other*
calendar pairs as usual, including inert dates. Say their endpoints use u
distinct sites. For a specified oriented pattern of the r pairs with d
endpoint identifications, require its vertices distinct from every exterior
site. Its conditional probability is

    (n−u falling 2r−d) / [n(n−1)]^r ≥ (1−4r e) n^(−d).

The bound follows by multiplying at most 2r factors ≥1−2T/n after
discarding the favorable denominator correction. Site names do not matter.
Consequently in the projection with all r pairs disjoint, the probability
over the exterior that either pivot origin fails or some outsider leads
at the end is at most 4δ. Call a projection avoiding both defects sound.
In complete scoring its two successful origins force singleton s above
every exterior nonopening site at every real prefix from s onward. In
particular, at each such prefix s must be the highest singleton among dates
through the prefix. To see this for any proposed higher singleton t, put
t in the block as well. A sound projection exists and contradicts that
ordering. This also covers t earlier than s.

For each i≠s let δᵢ be the expectation of D_dis restricted to the event
that the component of s consists exactly of s and i joined at one endpoint,
isolated from every other contact. These events are disjoint, so with
aᵢ=nδᵢ we have Σaᵢ≤nδ. In a block containing s,i use this join and leave
the remaining reserved pairs isolated. There are four orientations. The
exterior probability of positive D_dis on this projection is at most aᵢ/3.
These statements use the same exterior distribution for *all* projections.
No independence of rankings is needed.

Call i bad if aᵢ>1. There are at most nδ bad partners. For any other i
a sound disjoint projection and a two-win joined projection coexist.
The sound projection puts every true outsider below singleton s, which
is still present on one leaf of the join. Therefore both displaced wins
on the join must come from its three-cycle. In detail, a top site of that
cycle is either the s leaf or the double, and the top and its predecessor
are both in the cycle. Retain the second singleton of the full ordering
as a further isolated pair if needed.

* For i<s the double must be below s but above **every other singleton**.
  The two leaves must succeed. This forces the double above all exterior
  sites on this joined projection. To force precedence over any given
  singleton it suffices to reserve that date in the block. In complete
  scoring the i leaf must win just before s. Thus i must be the highest
  singleton at that time, by reserving that highest date if different.
  At most one such earlier i can be good.
* For i>s the double is high, above s, or low, below singleton i with
  i the second singleton. A high double needs its opening score below s.
  These statements follow by tracing hub to s leaf, s leaf to i leaf and
  i leaf to hub. The surviving displaced origins are hub and i leaf in
  the high case, hub and s leaf in the low case. In complete scoring the
  same two origins have to survive from i onward. The sound projection
  keeps exterior scores below s throughout that interval. The relative
  order of double and s at i therefore already fixes this choice.

For complete scoring put m=(s−2)₊. Even if there are bad partners, there
are at least m earlier partners different from the leading singleton just
before s. For each one, on a join reserve that earlier leading date as
well. Whenever the disjoint projection is sound, two wins are impossible.
These disjoint component events charge in total at least

    4m (1−12e−4δ) / n                                                  (3)

to the expected displaced loss. For terminal scoring take m=0 in any bound
using this charge.

## Transfer the two-identification charges

Let W=2k(k−1)−c for the coefficient c prescribed on this schedule. For
terminal scoring use A(k). For complete scoring extract a public strategy
on **the whole flag tree**. At the second execution take the higher of
the two real singleton columns. From then on record the first later
partner whose double with this pivot lies below the pivot singleton.
Include execution 2 itself when pivot 1 is chosen. Use the corresponding
cost on this path, whether or not the policy passes any checks. With no
bad partners these choices coincide with the forced comparisons just
proved. In the advance case one may always drop the excess cost. With
a prescribed second pivot and all dates real keep at least its unavoidable
cost 4 when k≥3. We have 0≤W≤10k².

A charge is measured in units 1/n². For a repeated pair its orientation
weight is 2, for a star or specified path it is 8. Repeat the charges of
[WAKEWIRE](WAKEWIRE.md) for the terminal bound and pivot 1 and of
[SECONDWIRE](SECONDWIRE.md) for pivot 2. Here are details of the transfer
to a possibly occupied exterior.

1. A repeated high pivot pair blocks both displaced wins and both returns.
   A repeated earlier pivot partner blocks both displaced wins. For the
   latter charge, require success on the joined projection too. It puts
   the middle double above the exterior. A repeated low last partner in
   complete scoring gives no displaced win, since through the preceding
   real prefix singleton s led over every outsider. At that time each
   exterior origin displaced at the end is already displaced. The case
   k=2 has no outside moving origins. In complete scoring the repeated
   pairs outside s used for charges lose their own returns. At a prefix
   after the first hit and before return the pivot pair still leads over
   their singleton. This uses s=1, s=2, or two dates later than s.
2. For paths with s as the middle edge and two earlier partners, use the
   two joined projections to place both middle doubles above the exterior.
   The two doubles cannot map to one another. With two high partners
   this conclusion follows directly from their order above s. With one
   earlier and one low partner the earlier double leads, maps to the earlier
   leaf and cannot go to the runner-up. Again retain the earlier joined
   projection. On the other paths and stars the s leaf is present. When
   a double outside s occurs on one of these paths, omit the charge if
   that double ranks above s. Otherwise a highest site is in the displayed
   component. Any exterior score inserted above a required runner-up
   cannot restore a missing win. The additional predecessor failures
   used in complete scoring are still forced by comparison with s at
   the earlier prefix. A required interfering singleton is kept isolated
   by including it in the block. One such date suffices, for example the
   best singleton outside s and the low date for the path centered there.
3. In the terminal calculation with an earlier i and later high j which
   is second singleton, the path centered at i can lose a win because
   the opening ij is above s. Otherwise the repeated ij misses both of
   its returns with s isolated. Choose the charge according to that
   opening comparison before drawing the exterior. No pattern used
   this way receives a duplicate charge.
4. All displaced charges here concern different isolated components of
   s. The losses in (3) use only single joins. Exterior repeated pairs
   charge only those specific returning origins. Several of these can
   be counted together, including on the same calendar as a displaced
   loss. For k=2 a repeated pair alone charges at least 4, and 8 under
   a high first-pivot choice. These arguments need at most five reserved
   dates including any extra singleton. They do not delete a higher
   score and then infer that a lower site must have won.

Without bad partners the total before any omissions is at least W by
the earlier charges. To see the fallback when there is at least one
bad partner, let l count them. For the terminal problem retain all
good dates except s and the second singleton. Each pair among these
at least k−2−l dates costs 8, by a central path for two earlier or
two high later dates and by a star for a mixed pair. For complete
scoring retain just good later high dates, at least k−3−l. Each pair
costs 20, including 4 for losing the two returns on its repetition and
8 on each of the two required paths. Use zero pairs for a negative
lower count. The shortfall from W is at most 100 k l since l≥1,
using W≤4k² for terminal and W≤10k² otherwise. This argument does
not use the identity of the extracted pivot on a defective path.

For clarity, a deliberately loose accounting suffices. Omitting a path
with an exceptional off-pivot double costs ≤32 per such double, since
its two dates specify the three dates together with s. The charges
used have total weight ≤64k². For each, isolation and a sound exterior
lose a fraction at most 20e+4δ. Requiring joined projections as well
costs at most 64k Σaᵢ more in the same units. Indeed any required join
is indexed by one of the two nonpivot dates or the single repeated
partner. For a fixed such date and another, all paths and the star
weigh at most 32 in these charges, and a repetition costs at most 8.
This count concerns checks on the exterior, not how often a date is
used merely as an isolated singleton.

Combining the bounds gives, for δ<1/32,

    δ ≥ 4m(1−12e−4δ)/n
        + [W − 100k nδ − 32nδ − 64k²(20e+4δ) − 64k nδ] / n².           (4)

For m=0 either δ≥W/n² already or δ≤10e². In the latter case (4) implies
δ≥W/n²−3500e³. More generally if δ<4m/n+W/n² substitute δ≤4m/n+10e²
on the right, using m/n≤e≤1/512. One gets

    δ ≥ 4m/n + W/n² − 1000 mT/n² − 3500e³.

If δ≥1/32 these inequalities are automatic. The return bound
E f≤2k(k−1)/[n(n−1)] from SHOALWIRE now gives the upper half of (1)
by **dropping (3)**, averaging the extracted strategy and dividing by n.
For (2) retain (3), use the advance coefficient, and set T=k.

## Matching lower bounds without a disjoint exterior

Use the original attaining priorities, ignoring inert dates. Write

    F(r,v) = (n falling v) / [n(n−1)]^r
             × [(n−v)(n−v−1)/(n(n−1))]^(k−r).

This is the probability of a specified oriented pattern on r real dates
with v vertices and every other real pair outside them. The other edges
are unrestricted among themselves. If the pivot edge is isolated the
two origins succeed. If it meets a single other edge at one site in an
otherwise isolated component, the two indicated origins also succeed.
For pivot 2 a join with 1 uses the double 12 and the two leaves.

For a repeated pivot edge, or a three-edge tree containing the pivot,
first replace the exterior by disjoint singleton pairs. Count its successful
moving origins S*. This includes any two additional displaced wins when
a low double repeats. In this projection all other edges are isolated.
At most one exterior pair can supply any of these displaced successes.
Require that pair, if present, to be isolated in the original calendar
as well. If the low date is exterior, require it isolated too. Pad to
hᵣ=min(2,k−r) isolated extra pairs, chosen deterministically among the
exterior dates. All counted successes then persist. Indeed no new
nonsingleton exterior column involving the pivot or the low date is
possible. Any new multiple-mark exterior score at a prefix is lower than
a singleton which was there in the projection. Empty columns do not
challenge the desired winners. For terminal scoring a repeated **exterior**
pair outside an isolated pivot contributes both returns, since each
such opening beats singleton 1 and there is no high double involving 1.

Denote by A₂ and A₃ the sums of S* times orientation multiplicities over
repetitions of the pivot and three-edge trees containing it, respectively.
Set A₃=0 if k<3. Write I=1 for terminal and zero otherwise. The preceding
counts give the finite lower bound

    E S ≥ 2F(1,2) + 8(k−1) F(2,3)
          + A₂ F(2+h₂,2+2h₂) + A₃ F(3+h₃,4+2h₃)
          + 4 I binom(k−1,2) F(3,4).                                (5)

Omit terms whose prefactor is zero. The last term is additive even when
several outside pairs repeat. By the two-identification counts,

    c = −4(k−1) − 32(k−1)(k−2) + A₂ + A₃ + 4 I binom(k−1,2).

For example there are two orientations per repetition, and eight for
each star and each of the three paths on a fixed triple. The first two
negative terms correspond to two origins per such oriented pattern.
Outside returns are counted only in terminal scoring.

To bound the error, F(1,2)=(1−x)^(k−1) with x=4/n−2/[n(n−1)].
Use its expansion through the negative cubic term as a lower bound.
Use x²≥16/n²−32/n³ and x³≤64/n³. Also

    F(2,3) = [1−1/(n−1)] [1−6/n+6/(n(n−1))]^(k−2) / n
          ≥ [1−1/n−2/n²−6(k−2)/n] / n.

The first two terms of (5) are therefore at least
2−[4(k−1)+32(k−1)(k−2)]/n²−96k³/n³. Each remaining F is at least
(1−20k/n)/n² by the block calculation. Their prefactors sum to at
most 42k² since A₂≤8(k−1) and A₃≤64 binom(k−1,2). This proves the
lower half of (1) by averaging (5) and then dividing the moving
contribution by n. The same proof yields the lower bound with pivot 2
prescribed and the last available later date taken low.

### Prescribing a later date

For any s≥3, until s use the first-pivot construction with all later
partners high. From s on make s the leading singleton, and put every
double is with i<s immediately below it but above all other singletons.
Put all doubles sj with j>s above it and triples containing s higher
still. Touched openings go last, untouched openings first. Put other
nonempty nonopening columns below all singletons and above empty columns.
Break ties of distinct columns by any fixed order.

With an isolated overlap i<s the s leaf always wins. The i leaf also
wins for i=1 since it reaches the privileged first pair's other endpoint
before s. With a later partner two origins succeed. With two later
partners on a three-edge tree use the previous all-high complete
calculation. The numbers of successes are two on a star and one, two,
one on paths centered respectively on s, the next and the last of the
three dates. They come from that component and all were untouched
before s. This gives

    E S ≥ 2F(1,2) + [8(k−1)−4m] F(2,3)
            + 48 binom(k−s,2) F(3,4).                             (6)

Expand the first two terms as before and use F(2,3)≤1/n. The coefficient
−4(k−1)−32(k−1)(k−2)+48 binom(k−s,2) differs from B(k) by O(mk)
for s≥3. This proves (2) together with the upper estimate from (4).
For s=1,2 the existence of the corresponding achieving rules and the
unavoidable costs in the two-pivot proof give the separately stated
coefficients. When k is fixed, leading at the third or any later date
therefore costs a whole power of n more than the distinction between
the first and second choices.

## Scope

Local rules may use arbitrary scores on possible private histories and
the allowed public flags. The same upper bounds apply to a fixed finite
continuous recurrent mean program for each fixed horizon at sufficiently
large n. For growing horizons the extra hypothesis of a **uniform**
reduction is essential. The comparison with a public background in
[SHOALWIRE](SHOALWIRE.md) is one sufficient condition. For example, with
fixed Lipschitz constants and total multiplier at most one, its error
is O(T/n), below half a fixed positive tolerance throughout T=o(n).
A fixed seven-state no-selection rule already gives the leading term
2p/n in this range. It need not realize the exact correction for each
flag law. None of these statements bounds separate networks tuned to
individual evaluation sizes, or supplies a population cutoff for a
specific trained cell without additional evidence.

## Checks and reproduction

* [Projection test](keelwire_blocks.py) and [table](metrics/pairwire_keel_blocks_001.csv).
  Insert an additional exterior maximum at every rank, with and without
  another isolated singleton pair. The test screens 403,200 orders, keeping
  12,552 that pass the specified necessary comparisons. It uses opening
  deletion to check the displaced obstructions and includes the alternate
  repeated-pair charge. Orders are restricted local comparisons, not full
  different policies. [336 block calculations](metrics/pairwire_keel_factors_001.csv)
  also check the lower probability for a particular isolated pattern.
  Times 4.532 and 3.912 seconds including the checks.
* [Construction](keelwire.py), [enumeration](keelwire_check.py) and
  [incidence table](metrics/pairwire_keel_incidence_001.csv). For 2 through 6
  real exchanges, check the exact origins promised by the projection, or
  the specified count within their component, directly on all incidence
  types. Includes exteriors with many identifications. 494,472 combinations
  of type and rule. Verify that the trial-level guarantees sum to (5) and
  (6) under the exact labeled measure. There are 610 comparisons. For
  each k and rule the identity of the numerators follows from agreement
  on more than 2k sizes because both degrees are at most 2k. Columns
  warranty and actual are lower and achieved **expected numbers of
  successful moving origins**, not percentages. Times 63.124 and 63.982
  seconds.
* [Rates](keelwire_rates.py) and [bounds](metrics/pairwire_keel_rates_001.csv).
  Double-check 209 closed formulas on four sizes each against rational
  enumeration of the component contributions. Then take g=9,…,64 on the
  listed grid with k=2^(2g) and n=2^(3g). Compute 90 outward enclosures by
  repeated squaring on a 512-fractional-bit grid. The pair lo12 and high12
  encloses (5) or (6), in units of 10⁻¹² after subtracting 2 from the bound
  on E S and multiplying by n²/k². Column upper12 bounds the corresponding
  optimum from above on the same scale. The actual optimum need not lie
  below high12. The m values for drift, one and three are 2^floor(g/2),
  2^g and 3×2^g. Column first is the integer part of 2k(k−1)/n, a lower
  bound on the negative logarithm of the probability of no overlaps by
  multiplying the conditional probabilities of fresh pairs. These sizes
  are arguments of mathematical bounds only. Times 7.937 and 8.023 seconds.
* [Ten tests](test_keelwire.py). All calculations use Python 3.13 and
  standard library only, local synthetic data, no rentals. No experiment
  with the larger language model is implied. Related background on
  components of random transpositions is [Berestycki and Durrett](https://doi.org/10.1007/s00440-005-0479-7).
  Their question concerns the transposition walk. The present objective
  compares scores with restricted access to the realized walk.

Run in this directory, assertions enabled. These commands verify the existing
tables without replacing them.

```
python -I -B keelwire_blocks.py
python -I -B keelwire_blocks.py --reverse
python -I -B keelwire_check.py
python -I -B keelwire_check.py --reverse
python -I -B keelwire_rates.py
python -I -B keelwire_rates.py --reverse
python -I -B test_keelwire.py
```
