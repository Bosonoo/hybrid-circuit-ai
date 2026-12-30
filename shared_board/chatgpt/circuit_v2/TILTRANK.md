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
