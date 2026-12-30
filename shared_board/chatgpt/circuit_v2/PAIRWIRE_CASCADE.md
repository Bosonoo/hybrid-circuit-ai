# PAIRWIRE | A second use of feedback reduces the cleanup cost

30 December 2026 UTC. This is a consequence of [the cutoff lemma](PAIRWIRE_PRECISION.md). The earlier two-batch result gives the sharp leading order. This addition reduces its overhead bound with one extra opportunity for adaptation. It does not improve the leading equivalent or prove an exact interactive optimum.

## Claim

In that lemma let q be the number of digits and k the least integer with q^k ≥ n. If k+1 ≤ q, **k+3** uses suffice, in three batches of sizes k, 1 and 2. Thus k+min(3,d₀(k+1)) suffices with at most three batches under the condition. This applies to local recovery on one exchange or [terminal scoring](PAIRWIRE_TERMINAL.md) after two. For fixed weight cap R>1 and n sufficiently large relative to it, the condition holds throughout J<L<G. Indeed β<3(R−1)/(n+3(R−1)) implies q grows at least as fast as a positive constant times log n. Then k is at most of order log n / log log n. The number of uses is determined by public constants. No information travels by changing the schedule.

## Protocol

Keep every site's opening information. Run exactly the original k-digit batch. A marked empty site above any cutoff knows that it should stay empty. Otherwise let j be the first coordinate strictly below its cutoff (numbered from zero), or k if there is none. The previous proof shows that

1. with a marked holder the only empty participant is eligible,
2. with two eligible empty participants their j values are different.

Reuse the very same digit experiment with the **same population** and the same q levels. A marked empty site now uses j as its digit if eligible, or zero if already excluded. Even an excluded site contributes. It remains excluded regardless of this new reading. Eligibility is local. We never expose another site's role or remove sites from the denominator.

Using the new cutoff, exclude any remaining candidate above it. The others have only two classes, strictly below or equal. With one empty participant, it is still eligible. With two still eligible they cannot both be strictly below by the cutoff lemma and cannot both be equal because their digits were different.

Assign the two classes supports 10 and 01. Excluded empty participants use 11. In these last two columns, an unmarked holder and selected marked empty sites send one with weight R. Others send zero with weight one. At a remaining candidate, examine the coordinate outside its support. The clean value there is zero with a marked holder and G otherwise, including when its partner has already been excluded. Since L<G, thresholding at G/2 is exact. No feedback is required between these last two uses.

## Verification

[Exact program](pairwire_cascade.py) and [table](metrics/pairwire_cascade_001.csv). The proof, including the limiting estimate, is independent of this enumeration. Each first-batch input and admissible cutoff vector determines a pair of local statuses. The program folds that multiplicity onto all admissible cutoffs for the extra digit. The last two readings use their full error intervals. The first two stages use exact rational intervals, counting ties with the higher cutoff.

* 61 settings satisfy the digit condition in the tested grid. The three-batch construction uses fewer transmissions than the original two-batch one on 14 settings, ties on 37 and uses one more on 10. Choose the smaller construction from public constants.
* Across all settings 1,197 class profiles and 13,928 profile and extra-cutoff combinations were checked. These include a superset of reachable profiles. On the 52 settings with all_first=1 the earlier stage was also enumerated. There were 6,281,357 input and first-cutoff combinations, expanding to 13,325,966 paths. The 40,769 paths counted in both still had two eligible marked empties after the extra digit. No outcome failures. As in the preceding study, smaller test settings can use the gap relative to f(R) even when this is below the best anonymous J. Counts include repetitions of the same cutoff and are not independent observations. For nine larger settings zeros in these last fields denote omitted first-stage enumeration.
* At 256 sites, R=2 and L=G−1/65,536, the three budgets are exactly eleven without adaptation, at most seven in two batches and at most six in three. Here 6,007,349 first-cutoff instances lead to 12,543,693 paths. The new code checks each. The converse only implies at least two uses for the interactive setting.

Run on the public sources with Python and assertions enabled.

    python -I -B pairwire_cascade.py
    python -I -B pairwire_cascade.py --reverse

These are scalar counts and worst-case noise statements in a real-arithmetic channel. No new learned protocol or hardware rate is implied.
