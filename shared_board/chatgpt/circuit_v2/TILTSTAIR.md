# TILTSTAIR | Where a binary entropy ceiling is flat

30 December 2026 UTC. Follow-up to [TILTSIZE](TILTSIZE.md), [TILTSCALE](TILTSCALE.md) and [the projection comparison](TILTMASS_PROOF.md). The power-size answer and its continuous upper envelope are known from those studies. Here the word count can be **between** powers. The following proposed results and checks follow the algebra, before the new enumerations. This is a mathematical study. Nothing is inferred about the intelligence of a trained system, or about historical priority.

## Proposed law

For n independent bits, with possibly different biases, let M be a cap on the number of words whose self-information is at most the Shannon entropy, including all ties. Zero-probability words never qualify. Use nats and measure the ceiling by the supremum of exp(entropy). Write r=floor(log₂ M), R=2^r and d=n−r. Consider n≥r+5.

* **Flat intervals.** When n−r−1≥8M the ceiling is exactly F=R d^d/(d−1)^(d−1). In particular all caps in [R,2R−1] give the same answer once n≥8(2R−1)+r+1.
* **Linear counts.** For every fixed real L>0, for all sufficiently large n and **every** 1≤M≤Ln, the exact ceiling is the largest of the following r+1 expressions. This is an eventual claim, without a proposed common finite cutoff for different L.

        b = 0,...,r       a = min(n−b, floor(M/2^b)−1)
        B(b) = 2^b min_{0<y≤1} (1+y)^a (1+y²)^(n−b−a) / y².

  Here b=r gives F. The alternatives allow b fair bits, a single rare symbol on one of a positions and no other change among the nonfair bits. This describes the words counted at the limiting threshold approached from below. It is not a restriction to sources supported on those words.
* **Switching.** If M≤n+1, only b=r and b=0 should be needed eventually. In the proportional regime compare F and e²M²/4 to leading order. A length (e/2+ε)M suffices for the flat law for large M. For any positive ε there should be arbitrarily large counterexamples to sufficiency of (e/2−ε)M. This constant concerns a uniform rule for every cap and all larger lengths.
* **More than one word per position.** The proposed leading ratio to e n M in the linear regime is the larger of R/M and

        (e/4) × max_{b≥0 integer} min(2^b n/M, M/(2^b n)).

  Thus allowing almost twice as many words need not make the ceiling rise, even in this regime. We do not predict that a single all-half construction or the face alone is always best.

These claims also concern the optimized exponential sum of additive binary costs, on the **strictly** qualifying side with cost less than one. The entropy result uses a limit of genuine product distributions, not an assertion of attainment at the limiting distribution.

## Independent checks specified before enumeration

1. Every ordered multiplicity vector for costs 0,1/4,1/2,3/4,1 at n=5 through 17 and for costs j/8, j=0,...,8 at n=8. Retain all cases with actual count m≤4n and n≥floor(log₂ m)+5. Compare the optimized exponential sum with the largest proposed value for the **actual** cap. Count any strict excesses, suboptimal scores, equality shapes and interval overlaps not decided. This is a stress test outside the explicitly proved range as well. A finite failure at a small dimension does not refute eventual validity.
2. Compare every candidate at M=1 through 512 and lengths obtained by rounding M/8, M/2, 3M/4, 5M/4 and 11M/8 upward, or taking M−1, M, 2M, 8M+r+1 and 12M. Deduplicate within each cap and apply the dimension restriction above. Report the best candidate and any ties or unresolved comparisons. Check the flat theorem in its finite range. Track the first length on or beyond M−1 where F meets or exceeds the b=0 value at M=3×2^j and M=2^(j+2)−1, j=3,...,18. Check both neighbors. Report failures of the universal guess that F always suffices and any exceptions to the asymptotic comparisons at small sizes.
3. Independently check counts by direct polynomial coefficients and combinations, and use outward integer intervals for the minimizing arguments and the objective. Check a sample by direct rational powers. Repeat in a separate process, reversing traversal. Include the strict threshold, feasible approximation, counterexample and tie cases. Preserve failed comparisons. No fitting or external data. One local CPU, maximum 900 seconds per enumeration, no paid costs. Method development and checking are separate. The central evidence is the proof, not agreement on this finite grid.

The earlier problem of every integer cap in every dimension remains broader. No new claim is being made for unrestricted dependence between letters, larger alphabets, or caps of unbounded ratio to dimension outside the finite flat range.
