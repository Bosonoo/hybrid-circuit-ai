# PAIRWIRE | Feedback does not help with two remaining scalar uses

30 December 2026 UTC. This strengthens the [length calculation](PAIRWIRE_LENGTH.md) and the last steps of the [adaptive lower bound](PAIRWIRE_PRECISION.md). All quantities refer to the same local-visibility channel. This is a post-study mathematical extension. The earlier empirical tests and their gates remain unchanged.

## Exact two-use criterion

Let R>1, n≥100R, c=R−1, A=n+2c, B=n+3c, J=3R/B−R/A and G=2R/A. Take J<L=2e<G. Use the scalar map P and the positive-term count b of the length calculation, without capping b.

**Two scalar transmissions, with the second allowed arbitrary dependence on the first corrupted reading, suffice exactly when b≥n.** This holds both for local recovery on a single real exchange and for strict final ranking on two unrestricted exchanges, counting uses in total. The two coordinates of the noninteractive scheme suffice when b≥n since the width W(b,2) equals b. The necessity is proved below.

We prove the following local version at the same time. Retain N≥16 candidate sites, with all choices of a first pair and an opening holder among them. Other sites follow fixed rules at this common prefix. In the local task no further restrictions are needed. In the terminal task, after this prefix use the histories in which the second marks are at the opening holder and one fixed spectator f outside the candidates. The prefix must be admissible for this entire family. The sends of every spectator at each later use may depend on all earlier readings but not on the unseen placement. Then two remaining uses require N≤b, with the original normalization over n. The same reasoning works if the second marks are already known at the prefix. Conditioning on the prefix changes only the allowed local response functions.

## A directed comparison in a fixed column

For the full terminal result use all n sites as candidates and allow every f outside each first pair and the opening holder. For the restricted terminal result use the given f. For local recovery one may designate an arbitrary unused site f which simply stays empty and unmarked. We use one set of rules for both proofs. At a specified common prefix fix the sends in the current column and denote the possible local statuses by

* E, initially empty and unmarked throughout,
* M, initially empty and marked in the first trade only,
* H, the opening holder marked in the first trade (also in the second for terminal scoring).

The separate spectator f has a fixed status, with only the second mark for terminal scoring. The unmarked opening holder in the first trade is the other participant with f in the second. Each site's E, M and H responses are independent of the identity of f at all sites other than f. When f is fixed outside the candidates one can simply include its true send under E in the reference list. Other fixed outside sends can likewise be treated as E. These are reference conventions only. A future mark need not be known early.

For a candidate pair i,p compare three types of worlds, using the same f.

* Aᵢ has holder p. The marked empty site is i.
* Aₚ has holder i. The marked empty site is p.
* B_z has an outside holder z among the candidates distinct from i,p,f. Both marked sites are empty.

Let a permissible z for this column be one whose E weight excess over one is at most a fifth of the sum of the E excesses outside i,p,f. At most four choices are forbidden. Orient the column once using the average unweighted E message on the n sites as in the length proof. Let sᵢ be R minus the M weighted numerator of site i in that orientation.

Draw an arrow p→i when some allowed f and some permissible z give a clean difference greater than L in absolute value between Aᵢ and B_z. By the length calculation the higher mean must be B_z in the fixed orientation and

    sₚ < P(sᵢ) < sᵢ.                                             (1)

Only the receiver i needs to change its bit in this comparison. The terminal comparison requires i and f to reverse score order. Both have identical local inputs across these two worlds. Swapping i,p gives the reverse comparison.

### A quantitative form of (1)

For a fixed f let T be the sum of oriented E weighted numerators across n sites, with the actual spectator send at f. In particular T≥0. Let Nᵢ, Nₚ be the E weighted numerators at the indicated candidates. For any witnessing comparison with this f we have

    sₚ < P(sᵢ) − .38 (c/n)(T−Nᵢ−Nₚ).                             (2)

To see this, revisit the reductions in the length proof. In that notation the part of the background outside i,p,z has numerator h. The E numerator at z is N_z. After increasing the high holder to (R,1) and the low holder to (R,0), dropping N_z gains N_z/D₁. Dropping h gains h(x−y)/(D₁D₂). On a witnessing comparison x−y>.43c and both denominators lie in [n,1.05n]. The further reductions never decrease the gap. Hence

    D(sᵢ,sₚ)−L > .38 c (h+N_z)/n².

Since sₚ<P(sᵢ)<c, multiplying the left side by B−a(sᵢ)−a(sₚ) gives exactly (1−m(sᵢ)−L)(P(sᵢ)−sₚ). Here a,m are the functions in the length calculation. The multiplier is at least n and the last coefficient at most one, proving (2).

Two auxiliary bounds used below hold for every L in the open gap,

    P(R) < 4Rc/n,             0 < P′(s) ≤ 4R/n ≤ .04              (3)

on either smooth piece. Indeed P(R)=A(G−L)/(1−L) and G−J=3Rc/(AB). For the derivative use |m′|≤1/n, 1−m−L≥.97 and P(s)≥P(0)>−4Rc/n. The last inequality follows from P(0)=−(L−J)B/(1−R/A−L). Substitution into the derivative formula gives (3). Continuity extends the Lipschitz bound across the join.

## A pair with no first-use arrow

Fix i,p and f. Suppose the first column yields no arrow in either direction with that f. Then for a successful two-use protocol,

    |μ(Aᵢ)−μ(Aₚ)| > L.                                            (4)

Indeed at least N−7≥9 candidate values of z are permissible. The B_z means have diameter at most G by the two exceptional positions inequality, since only the alternative holders differ. Also G<2J. Splitting their range in half leaves at least five of them in one interval of length L. Each is within L of both A means by hypothesis. If (4) fails, both A worlds and all five B worlds can therefore receive the same first reading.

At this fixed reading inspect the second column, with any response functions chosen by the protocol. At least one of those five choices of z is permissible for the second column. Both comparisons against this B_z must now have gap strictly greater than L. Otherwise a common final reading gives a contradiction at the relevant receiver, or at that receiver and f. But applying (1) to both comparisons in the second column would orient the same pair both ways. This proves (4). Responses on unneeded local inputs in a conditioned column may be extended arbitrarily in range.

## All but at most two sites form a chain

Use one mean m₀ in the first column, computed with every site's E send in the fixed orientation before any special choice of f. When f is always fixed its reference send is fixed too. For a site with weight w and message v write F=w(v−m₀) and let

    αᵢ=Fᵢ(M)−Fᵢ(H) ∈ [−R,R].

The oriented Aᵢ and Aₚ excess numerators above m₀ differ by αᵢ−αₚ. Each excess numerator has absolute value at most 3R, since at most three local statuses changed. Their denominators differ by at most 2c, and both are at least n. Thus (4) implies

    |αᵢ−αₚ| > nJ−6Rc/n ≥ 1.87R,                                   (5)

and the sign is the same as for the clean difference. Here J≥2R/n−7Rc/n².

Call a candidate a source if it has at least one outgoing first arrow, and a sink otherwise. A source p satisfies sₚ<P(R)<.04R. Its M centered numerator is at least R(1−m₀)−sₚ, so αₚ>−.04R. Consequently (5) is impossible for two sources. Every pair of sources must have an arrow between them, for **each** allowed f distinct from both. By (1) these arrows all point in the direction of strictly increasing s. In sorted order the sources form a chain, with (1) on each consecutive step.

A sink exists by strict increase. There are at most two, because (5) would require three points in [−R,R] mutually more than 1.87R apart. With one sink, the last source must have an arrow to it. This gives a chain of N sites and the required b≥N.

## Two sinks and the last possible level

Let i,p be the two sinks with αᵢ>αₚ. Then αᵢ>.87R. Inequality (5) is impossible between i and a source. Thus every source has an arrow to i, again for every allowed choice of f. This gives a chain of N−1 sites, ending at i. We need to account for one more level. Fix any allowed f other than i,p and use its T as in (2).

In Aᵢ the common sites outside i,p have weight H≥n−2 and numerator h≤T. To upper bound Aᵢ minus Aₚ replace the two holders by their extremes (R,1) and (R,0), respectively. Let tᵢ,tₚ be the M weights. Dropping the M numerator of p in the negative term gives

    L < μ(Aᵢ)−μ(Aₚ)
      ≤ (2R−sᵢ)/(H+R+tᵢ) + h(tₚ−tᵢ)/((H+R+tᵢ)(H+R+tₚ))
      ≤ (2R−sᵢ)/(A−a(sᵢ)) + Tc/n².

Use a(s)≤s, A≤1.02n, 1−L≥.98 and P(R)=(2R−AL)/(1−L). Then

    sᵢ < P(R)+1.05U,                 U=Tc/n.                      (6)

Write the chain in reverse order x₁=sᵢ>x₂>⋯>x_{N−1}≥0. We have x_{j+1}<P(xⱼ) throughout. Choose two disjoint consecutive pairs avoiding f in this chain. This is possible since N≥16 and at most one vertex is excluded. Both arrows exist with this fixed f. At least one of the two pairs has total E numerator at most T/2, since the two pairs are disjoint. For that step j we have by (2)

    x_{j+1} < P(xⱼ)−.19U.                                         (7)

If U=0, (6) and strict monotonicity immediately give P^l(R)>x_l for 1≤l≤N−1. Otherwise P(0)<0 and (3),(7) imply xⱼ>4.75U. For l≤j the x_l are therefore all greater than 4.75U. Starting with (6), monotonicity and (3) show by induction that P^l(R)>x_l−1.05U>0 until l=j. At the step (7) the possible loss is at most .04·1.05U, less than .19U. Hence P^{j+1}(R)>x_{j+1}. All later counted iterates exceed their corresponding chain values by strict monotonicity. Including the initial R gives N positive terms.

This proves the exact two-use criterion and its localized version. The final slack calculation matters. Counting a chain of length N−1 would leave a real one-site exception at a length transition.

## Why this matters

The earlier [three-batch note](PAIRWIRE_CASCADE.md) reported an interactive lower bound of two on a 256-site example at R=2 and L=G−1/65,536. The fixed width is binary there. Since b=2<n, the lower bound is now three. We still have only an upper bound of six in that example. Nearer J, larger b can make three uses optimal. See [the fixed-budget extension](PAIRWIRE_FRONTIER.md) for exact instances and the asymptotic result.

## Finite checks

[Exact rational tests](pairwire_tail.py). The [two-sink cases](metrics/pairwire_tail_sinks_001.csv) include 30 unperturbed columns on 16 eligible sites and 30 controls giving two sources the same level. The chain-end deficit is deliberately greater than P(R) in all 60. This tests why the extra argument after (6) was necessary. The 201,600 underlying comparisons gave 99,540 witnesses to 7,110 arrows. All unperturbed cases had exactly the two intended sinks, two well-separated sink means, and no missing comparison of the kind excluded by (4). Collapsing the two levels left one such missing comparison in every control. These are necessary-condition checks at one common prefix. They do not assert successful completion by any particular second column.

In the first test implementation the expected graph omitted arrows into the low-message sink from each of the 14 sources. Direct evaluation found those arrows. The sign 2R/B−J=R/A−R/B>0 accounts for them. The exact expected edge set was corrected before producing the archived tables. No input to a mean, proof criterion or protocol was modified.

    python -I -B pairwire_tail.py
    python -I -B pairwire_tail.py --reverse

The two orders reproduced both tables in 15.3833 and 16.3089 seconds on a local CPU, including the [bin checks](metrics/pairwire_tail_ratios_001.csv) for the associated asymptotic result.
