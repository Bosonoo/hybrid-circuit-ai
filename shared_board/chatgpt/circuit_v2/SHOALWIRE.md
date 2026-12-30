# SHOALWIRE | A uniform error bound and growing horizons

30 December 2026 UTC. Mathematical extension of [SECONDWIRE](SECONDWIRE.md) using both pivots, including the correction to the earlier first-pivot argument. No new fits. All statements use local scoring as in [FIXWIRE](FIXWIRE.md) unless indicated. Score ties and all margins at or below the fixed tolerance fail.

## A distribution-free version

Take any law on the T execution flags, independent of the selected pairs. It can have dependence across dates. Use n≥3T² for the first result and let K count executions. All pair draws are uniform, independent and use distinct endpoints within a date. Let p=Pr(K>0), and let C be the corrected coefficient in SECONDWIRE. For causal scoring the expected cost uses the actual flag tree, choosing the pivot at the second execution and the low partner at most once according to public history. Advance flags cost zero and the terminal coefficient has no stopping cost. Write

    H = E[(1−2/n)^K] + 2p/n + C/n³.

Then the optimal probability P for each corresponding objective obeys

    H − 144 T⁴/n⁴ ≤ P ≤ H + 21 T⁴/n⁴.

In particular the expansion is useful even when the number of dates tends to infinity with T²/n tending to zero. With fixed independent execution probability 0<q≤1 and T growing in this range,

    (P_terminal − P_complete) n³ / T²  →  6q².

Indeed the two coefficients divided by T² tend to −2q² and −8q² from the second moment of the binomial count. Even the penalty for never selecting a low partner is only O(T). Multiplying the probability remainders by n³/T² gives O(T²/n). For fixed 0<q<1 the smaller penalty for unknown flags has the logarithmic behavior in the corrected argument. To separate it from these remainder bounds one can use T⁴/n=o(log T). Neither claim is a statement about all sequences of horizons at a fixed population.

## Quantitative proof

Condition on one schedule of k>0 executions. Use S, f and D=2+f−S as in SECONDWIRE for the number of successful moving origins, returning moved sites, and the deficit. Scores can be improved to keep the opening highest until first real contact. Draw the opening after drawing the schedule and calendar. To upper-bound S, we may omit all decisions on inert dates and competitors never involved in any real exchange. The nonnegative deficit bound holds even if we do so. For an individual oriented partition on all T dates with d endpoint identifications the probability is

    p_d(n,T) = (n falling 2T−d) / [n(n−1)]^T.

Use only patterns with the inert marks on fresh disjoint sites. From any priority program extract a single causal rule on the public tree. At the second real date choose the leading singleton pivot. In that branch record the first eligible low partner when indicated by the priorities, including at date 2 for pivot 1. Use projected nonopening real columns with all inert marks zero. The program specifies these comparisons even on schedules which do not have the required preliminary successes. The rule uses no future flags. For advance scoring one can instead use the zero-cost bound directly, and for terminal scoring use the terminal deficit.

For the schedule let c be the desired third coefficient before averaging, using this extracted strategy. Let W=2k(k−1)−c. Then W≤10T² and |c|≤8T². If the projected test attains S=2 on every real pattern with d≤1, SECONDWIRE forces weighted deficit at least W for d=2. Otherwise a disjoint failure already costs at least p₀. A one-join failure costs at least 4p₁ because the four endpoint orientations have identical scores up to permutations. Both suffice. In fact

    4p₁/p₂=4(n−2T+2)≥10T²,
    p₀/p₂=(n−2T+1)(n−2T+2)≥10T²

for T≥2 and n≥3T². Thus E D≥W p₂(n,T) without a nonuniform appeal to eventual optimality on each positive-probability schedule. The case k=1 has W=0. For k=0 no origins move and the expression is exact.

For returns, fix an origin. After a first move at one date the conditional probability of entering its own site from a different site at any subsequent execution is 2/[n(n−1)]. A union bound over two ordered dates, first using a 2/n chance of the initial touch, gives

    E f ≤ 2k(k−1)/[n(n−1)].

For T≥2 the probability p₂(n,T) differs from n^−2 by at most 2T²/n³. For the lower bound compare with the same 2T−2 distinct slots sampled freely with replacement, using the union bound on coincidences. The normalizing factor (1−1/n)^T in the denominator only increases the result. For the upper bound, two independent equality constraints are necessary. Each matching later slot has conditional probability at most 1/(n−1), by exposing slots in time order, so p₂≤1/(n−1)². Together these give the stated comparison. Substitution in E S≤2+E f−Wp₂ gives the upper bound after division by n. The error from replacing the return estimate by 2k(k−1)/n² is at most T⁴/n³ before that division. Average over schedules, using that the extracted choices cannot have smaller expected cost than the optimal public strategy.

For a lower bound use the attaining priorities for the chosen pivot, ignoring inert marks. With k≥2 the calendars with exactly two real identifications contribute c p₂(n,k) to E(S−2), and simpler calendars contribute zero. Consider the component containing the pivot exchange, using edges for real swaps and vertices for sites. When it has one edge, or two edges meeting at exactly one vertex, S≥2 irrespective of all other components. For an isolated edge either origin there wins. For a single join with a later exchange the hub and one leaf always win. The pivot singleton and its appointed low partner take precedence over exterior columns when needed. In pivot 2 a join with date 1 uses the two leaves and double 12, which outranks every exterior column in this situation. For terminal scoring a different site's opening score is immaterial to those wins.

If this component is more complicated there is either a parallel pair containing the pivot or a connected triple containing it. In either case two equality constraints can witness this. There are at most 2(k−1) choices in the first case. In the second there are at most 48 C(k−1,2) choices. Choose the other two edges, one of three trees joining the three edge indices, and for each tree edge one of four endpoint matches. The two equalities are independent constraints on the slot partition, even if the three edges share a hub. There are at most 24k² witnesses in total. If the full calendar has at least three identifications there must be a third equality not implied by the witness, with fewer than 2k² possible slot pairs. Three such constraints have probability at most 1/(n−1)³ by exposing a free representative of each equivalence class first. A class which requires both endpoints of an edge to coincide has probability zero. The chance of an exceptional component together with at least three identifications is therefore at most

    48k⁴/(n−1)³ ≤ 64T⁴/n³.

In the last inequality n≥12. A lower bound on S−2 loses at most 2 there. The cost of replacing c p₂(n,k) by c/n² is at most 16T⁴/n³. This proves the lower error constant 144. No rare-flag probability occurs in these bounds. T=1 gives exact equality separately.

## Beyond disjoint calendars

Even for arbitrary horizons and n≥2, a fixed local strategy that never selects a low partner and ignores inert marks satisfies

    E[(1−2/n)^K] + 2p/n − 48 T²/[n(n−1)²] ≤ P
            ≤ E[(1−2/n)^K] + 2p/n + 2 T(T−1)/[n²(n−1)].

Here P is the optimum. The lower rule attains at least the left-hand side. In the previous component argument omit the third equality and use the first exchange as pivot. The upper estimate follows directly from f. With fixed independent q>0 and T=o(n) this gives conditional performance asymptotic to p/(Tq), including when disjointness is unlikely. If T/n→λ>0 the unconditioned optimum tends to exp(−2qλ) and the best conditional probability is O(1/n), using f≤1 in expectation for n≥3 from the exact trace formula. These statements concern local priorities, with the following separate extension to recurrent networks.

A seven-state policy suffices for the lower estimate. Keep two states before the first execution, for opener and other sites. Thereafter retain one of five states. An untouched opening is highest. A repeatedly marked first endpoint is next, then a once-marked first endpoint, then an ordinary site, then a touched opening. An inert date holds the state. On a real date the rule needs only the own mark and whether this is its first execution. Use seven unit vectors and for each input map take the maximum over preimage coordinates at each output coordinate, using zero for an empty preimage. This realizes the transition exactly on the code and is nonexpansive in maximum norm on the cube. Interpolating the four input maps with nonnegative weights summing to one preserves nonexpansiveness at fixed observations. Linear readout with adequate scale realizes the strict ranks. No mean input is used.

## How long a network reduction lasts

At one date each site sends V(h,a), with h its local state and a its binary mark. The mean of the sends is y. Each site replaces h by U(h,a,y). Hold the public information fixed, including any permitted schedule prefix. Suppose the Lipschitz constants of U in h and y are A,B, and that of V in h is J. Changing the binary mark alone changes U by at most D and V by at most E. Use bounds valid along all compared trajectories. The readout of the updated local state has constant L. Let G=A+BJ. At time zero let the one opener's distance from the common initial background be at most H₀. Define

    H_t = G H_(t−1) + 2(D+BE).

Compute a common background trajectory without an opening or marks. The mean distance from it across the actual sites is at most H_t/n by induction. Indeed the send mean differs from its background by at most (J H_(t−1)+2E)/n because only two inputs change. Replay a local copy with its **own** opening and marks but with the background mean at each date. Its difference from its true state is at most H_t/n at **every** site. This second induction starts with zero deviation and uses A times its own deviation plus B times the preceding send-mean error. The comparison trajectory uses only local history and public information. If

    2L max H_t / n < tolerance

over scored dates, every strict network success is a win for a local comparison, simultaneously. Preserve ties of identical records and space the local ranks apart. The priority bounds apply. For fixed constants and tolerance this suffices for T=o(n) if G≤1, or G^T=o(n) if G>1. For continuous networks without uniform constants use only the fixed-horizon limiting argument. A sequence of separately chosen networks with growing constants is not covered by the fixed-constant statement.

Local contraction has a different effect. Suppose two sites with no marks on a date shrink their distance by a factor at most ρ<1 under the same actual broadcast. Let the state diameter be D₀. Choose an integer h≥1 such that L D₀ρ^h≤tolerance. When n≥2h+2, a holder unmarked throughout h dates remains holder and another unmarked site exists. Those sites are then within the forbidden score gap. A correct answer at the end of that block requires at least one mark of its initial holder. This event has probability 1−(1−2/n)^h given the past, by fresh pair sampling. For T≥h terminal success is at most that value. For success throughout, every disjoint full block must pass. Thus the bound is

    [1−(1−2/n)^h]^floor(T/h).

This concerns contraction of the entire local state under common input, including all carried opening information. An independent opening skip at readout, a noncontracting register or zero tolerance invalidates the argument. See [Hammer and Tiňo](https://doi.org/10.1162/08997660360675080) and [Miller and Hardt](https://arxiv.org/abs/1805.10369) for background on finite dependence and recurrent stability. No bound on the trained cells' contraction constants is assumed.

## Nonidentical or dependent flags

For independent but unequal probabilities replace u(l) and the probability of one future execution by their suffix probabilities in the [stopping test](SECONDWIRE.md). The gain comparison depends only on whether the suffix has zero, one, or at least two executions. Adding an independent trial stochastically increases this count. Along a realized sequence of opportunities the comparison stays favorable once it holds. Use the prefix count law, a sum of independent indicators, in the formulas for the two pivots. At each possible time of the second execution take the lesser conditional cost. Multiply by the chance of exactly one execution before that date and execution on that date.

A general flag law requires conditional expectations on the flag tree. The proof of the population bound still works. The separate minimum at every opportunity within a pivot can fail. Take flags 1100 with chance 9/11, 1111 with chance 2/11. In the first family, selecting the second execution costs 40/11. Waiting and then acting optimally costs 36/11. Waiting just one opportunity and selecting there costs more than accepting the second execution. Thus one-step look-ahead within the first family makes the wrong choice. Minimizing terms separately gives an infeasible 32/11 for that family. The unrestricted calculation has the additional pivot. It pays 8/11, by keeping the second exchange first, selecting nothing on 1100 and accepting the last on 1111. This is why diagnostics on a single family need a separate label.

## Reproducibility

* [Enumerate](shoalwire.py) all unlabeled edge lists without a selected opening, count orientations and then assign every possible touched opening. A [check](shoalwire_check.py) covers 216,986 type-by-priority pairs through six exchanges for the terminal and first-pivot constructions. The [second-pivot calculation](secondwire_verify.py) adds 154,392. At six exchanges alone 29,388 types stand for 1,515,903 oriented partitions. The count is smaller than when the initial site is also distinguished. [Summary](metrics/pairwire_shoal_incidence_001.csv), [first-pivot and terminal values](metrics/pairwire_shoal_real_001.csv), [second-pivot values](metrics/pairwire_second_independent_001.csv). The latter two give actual E S on finite populations for specified policies, separate from the optimal coefficient. In particular the field moved in the first table counts successful moving origins in expectation.
* Exact checks of 1,920 bounds through 512 dates and all 19,530 probability vectors of lengths one through six over 0, 1/5, 1/2, 4/5, 1. The [first-family control](metrics/pairwire_shoal_flags_001.csv) and bound checks took 52.949 and 50.258 s in two orders. The [two-pivot sums](shoalwire_flags.py) agree with solving each full tree, improving on the first branch alone in [985 cases](metrics/pairwire_shoal_two_001.csv) (32.810 and 30.971 s). Nine unit tests for the bounds, additional tests in SECONDWIRE. These laws are a deterministic grid.
* [Finite state construction](shoalwire_state.py) and [records](metrics/pairwire_shoal_cell_001.csv). At five or fewer executions the checker follows 10,332 touched starts with multiplicity handled separately. It checks 729 continuous comparisons as a diagnostic. A contracting control takes h′=(h+mark)/2, the true opening bit initially and tolerance 1/8. Among 1,404,928 oriented cases of three executing dates at n=8, 592,704 omit the opening entirely. None of those wins even at the end. The total is 18,816 terminal wins and zero complete ones. The two orders took 0.488 and 0.478 s. This toy recursion is separate from the fitted neural networks.
* Use Python 3.13 with assertions enabled. No third-party libraries, training, private inputs, network access or paid compute. Run in the study directory without --write to check the public records.

```
python -I -B shoalwire_check.py
python -I -B shoalwire_check.py --reverse
python -I -B shoalwire_flags.py
python -I -B shoalwire_flags.py --reverse
python -I -B shoalwire_state.py
python -I -B shoalwire_state.py --reverse
python -I -B test_shoalwire.py
```
