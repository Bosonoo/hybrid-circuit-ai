# TILTRANK | How many words have probability at least exp(−H)?

This is a mathematical follow-up to [TILTSCALE](TILTSCALE_PROOF.md). Its proof and numerical results are already public. We predict a sharp constraint on entropy when the number of words meeting this condition is capped. The proof idea precedes these tests. No language model is fitted. There are no language outputs, personal data or assumptions that letters of natural language are independent.

## Prediction

Let P be a product source on n sites with q letters each. Let M count **all** words satisfying P(x)≥exp(−H), including ties, with H the source entropy in nats. Put d = log(q^n/M)/log q. Then

    M ≤ exp(H) ≤ M B_q(d).

Here B_Q(d) is the minimum of (1+(Q−1)v)^d/v over 0<v≤1. If the count is at most q^(n−j), the supremum of H is (n−j) log q + log B_q(j), for every integer j in [0,n]. In particular this is an upper bound for n fixed and for every choice of the n letter distributions, including zero masses. It can be approached by using uniform laws at the free sites and equal independent distortions on the others.

More generally let µ have full support and let both P and µ be products on finite alphabets. Take d=−log p/log Q for p the µ-probability of log(P/µ) ≥ D(P||µ). Use the [TILTSCALE](TILTSCALE.md) suffix condition on µ in order of decreasing likelihood ratio, with zeroes last. Predict D(P||µ) ≥ d log Q−log B_Q(d) with sharp infimum under p≤Q^(−j) when j is a positive integer and the two laws can vary. The exponential tilting identity and the simple counting upper bound on M are standard. The new claim concerns the finite reverse factor and the extremum at prescribed counts.

## Tests fixed before running

1. Use q=2,3,4 and all nonincreasing lists of q nonnegative integers summing to eight at each site. Divide by eight to obtain probabilities. Enumerate all unordered multisets of n sites, including deterministic and uniform cases. Use n from 1 to 10, 6 and 4 respectively. Group words by exact probability and count ties by integer powers. Check the entropy inequalities using actual d. For each q,n and each j record the largest entropy subject to the count cap, including the maximizing list. Test that at least one maximizer is present and verify the cap using integer powers. A finite palette is not expected to meet every supremum.
2. Change the reference law. For n from 1 through 4 use the fixed three-letter reference (1,2,5)/8 at every site and the same nonincreasing triples over eight as P. This places high probabilities at cheap sites under the reference. Repeat with the reference (5,2,1)/8. For each site rank letters by likelihood ratio, break equalities by larger reference probability and use the smallest Q allowed by this ordering across the sites. Check p and ties by integer or rational comparisons. Check the transform bound numerically with rational enclosures and report exact uniform-reference coincidences separately when applicable.
3. Check approaching sequences. Use Q from 3/2, 2, 5/2, 3, 4, 16, 256 and j from 1, 2, 3, 4, 6, 12, 100 and 1,000. The reference chance of the top letter is 1/Q. The source chance of a different letter is min(1−1/Q,1/j) times (1−δ) for δ=10^(−2),10^(−4),10^(−6). Other letters if present share their mass proportionally. Check that the qualifying probability has the claimed value and the relative entropy decreases towards the bound. Record actual gaps.
4. On n=3,4,5,6,8,12 bits replace independence by giving one word twice the mass of each other word. Expect the product conclusion to fail at some lengths. Keep all controls.
5. Count strict, exact, contradicted and unresolved comparisons, including incomplete cases. Reverse traversal with new processes and compare the sorted tables. Local CPU only, one hour per direction. Publish scripts, tests and counts alongside the two earlier finite checks. No extra data or paid service.

## Results on 30 December 2026 UTC

[Proof](TILTRANK_PROOF.md) · [Arithmetic program](tiltrank.py) · [Small tests](test_tiltrank.py) · [Display and witness verification](tiltrank_exhibits.py)

The sharp entropy bound holds. With a limit of one word at or above the threshold for twelve independent bits, the entropy supremum is about 4.966 bits. A source with dependencies can have almost twelve bits of entropy and one such word. This result concerns an independent source of finite strings. It neither bounds arbitrary neural sequence models nor shows that entropy alone determines memory performance.

* [Word counts](metrics/tiltcut_rank_001.csv). The nonincreasing lists of probabilities in eighths give 5, 10 and 15 site types. The three grids had 3,002, 8,007 and 3,875 source lists. Of these 14,884 lists, 13,298 had zero probabilities and 11,741 had noninteger d. There were 271 cases with ties at the threshold, including 145 in which only part of the positive support tied. Counting against exp(H) alone gave 126 equalities. At the reverse bound 14 full uniform laws gave equality and 14,870 inequalities were strict.
* [Entropy under each cap](metrics/tiltcut_rank_caps_001.csv). Of 106 comparisons 92 were strict and 14 attained equality at j=0. Entropies use millionths of a nat. Decode sites by discarding the initial s and reading one hexadecimal digit per site. Index the lexicographically sorted list of nonincreasing tuples of q integers totaling eight, starting at zero. Ties in maximal entropy keep the first index tuple. The field exact_L is the product of w^w over positive local integer weights. Qualifying words have a product of weights whose eighth power is at least exact_L. The ceiling for exp(H) is cap_num divided by cap_den. All maximum witnesses were checked by direct word enumeration.
* [Unequal references](metrics/tiltcut_rank_likelihood_001.csv). The first column is the reference weight out of eight on the first listed letter. The next three give length, numerator and denominator of Q. Of 2,000 comparisons, 1,996 were strict and four were equal, with 39 cases having threshold ties. Use the same eighth-power check with reference ratios. There were no unresolved comparisons or contradictions on either panel.
* [Approach from above](metrics/tiltcut_rank_limit_001.csv). All 56 parameter choices gave strictly decreasing positive gaps at each refinement, 168 comparisons. Gaps and costs in the CSV are in units of 10^(−15) nats. [Dependent sources](metrics/tiltcut_rank_negative_001.csv) violated the product inequality at all six lengths, with entropies in millionths of a nat. A further unregistered example in the proof preserves all marginal laws on small subsets. Its seven-bit unit test directly enumerates the source.

    python -I -B test_tiltrank.py
    python -I -B tiltrank.py
    python -I -B tiltrank.py --reverse
    python -I -B tiltrank_exhibits.py

Forward and reversed traversals in independent CPython 3.13 processes took 2.203 and 2.460 seconds. The five sorted outputs were byte-identical. The first invocation included --write. All nine unit tests passed. The exhibit program also uses [the binary](TILTSIZE.md) and [the finite-alphabet](TILTSCALE.md) comparisons. No training, personal content or paid work.
