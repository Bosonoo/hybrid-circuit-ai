# TIDEWAY | When almost all histories are easy

Research extension registered 30 December 2026 UTC after the six development size sweeps and before the 24 additional fits. Leave the MIDWIRE, PINWIRE and INKWIRE criteria unchanged. Reuse the two-trade experiment and the actual calibrated reader. Distinguish a uniform choice among labelled trials from a uniform choice among types and from noise on the common signal. The calculations below use no noise.

## Distribution

There are n sites with one initial holder. On each of T steps independently choose two distinct sites uniformly and declare their exchange real with probability q in (0,1]. An unrealized event changes nothing. A move takes place when the holder belongs to the pair and the exchange is real. Given every previous state its probability is 2q/n, so the probability of at least one move is

    m_n = 1−(1−2q/n)^T.

Any policy that keeps selecting the opening holder is right at every step with probability 1−m_n, tending to one, and on none of the histories with a move. We ask how well a fixed anonymous learner with continuous shared means can do **conditional on a move**. A correct selection must beat every other site by a fixed positive tolerance τ. This requirement is essential.

## A sharp limit for any fixed horizon

Use the [SMOOTHWIRE](SMOOTHWIRE.md) observation convention but require only continuity through zero frequency for each local history. Include the real or unrealized indicator of each event as public input. No names, audience size, unnormalized sums or participant pairing beyond local marks. For fixed T and q the limit superior of conditional success, even at the final selection alone, is at most

    [1−(1−q)^T]/(T q).

This value is attainable also for all selections from the start. For example it is 1/2 with two real trades and 3/4 when each is real independently with probability one half. The claim is about the conditional event of at least one move.

To prove it, first restrict to histories with all T pairs disjoint. Given any fixed schedule of j real events, choose the opening holder uniformly independently of these pairs. This is equivalent to fixing its identity, by exchangeability. A move occurs in the disjoint case exactly when the opening site belongs to one of the j real pairs. Each real pair has the same probability to have held it. The new holder is then the other site of that pair. Designate one representative noninitial site in each real pair, ensuring that for the pair with the move it is this new holder. These j sites have fixed records, one for each real event. With 1/n tending to zero, their scores converge to numbers that do not depend on which event included the opening holder. This follows by the background reduction for finite horizons. If two distinct events could both succeed at arbitrarily large n, including on different sequences of sizes, their limiting scores would have to exceed one another by at least τ. Therefore, eventually at most one of j possibilities can succeed. This is a one-in-j **upper bound**, not an assumption about random errors. Real pairs without a move actually contain two sites of the same type.

For n≥2T let P_n be the probability that the pairs are disjoint. It is the product for i=0,...,T−1 of C(n−2i,2)/C(n,2). Thus the probability of disjoint pairs and a move is P_n 2Tq/n. Its ratio to m_n tends to one for fixed T. Conditioning on a move is important here. Merely counting nondisjoint draws before conditioning would not suffice. For disjoint pairs and any schedule with j≥1 the mass of successful draws with moves is eventually at most 2/n times the schedule mass times P_n. Average over schedules, add the possibly successful nondisjoint draws and divide by m_n. In particular for all sufficiently large n the conditional bound is

    1 − P_n (2/n) [Tq−1+(1−q)^T] / m_n.

It has the stated limit. The proof also bounds the unconditioned full-history error below by P_n (2/n) [Tq−1+(1−q)^T].

A matching online rule on disjoint histories keeps the initial holder above all others until it is marked on a real event, after which that site's score stays low. Give every other site marked on the first real event an intermediate score. Others stay low. If the first real event moves the holder it has a unique nonopening participant. All later pairs are disjoint, so that participant stays correct. If any later event is the first move there are two indistinguishable early participants. Choose three score levels separated by more than τ. This is a continuous computation on binary contacts by polynomial interpolation, and needs no common mean. It succeeds on every history with no moves, even with intersections. This gives the limit and matches the lower bound on the leading 1/n term in unconditioned error. No such rule is added to a trained learner.

## Certificates to collect

For the original six fits and the separate 24 new fits take T=2, q=1/2. Use all 36 types. Certify whether each prefix selects its correct site at all integer n≥6, by outward-rounded arithmetic on intervals in 1/n. Keep the tolerance at one millionth on the 12-fold scores. Classify a negative result as proved if the largest possible correct margin is at most the tolerance. Numerical ambiguity is a separate outcome. Use dyadic endpoints at scale 2^160, real nonlinearities, stored weights as exact binary32 data, and h'=(h+9m)/10. Partition the full range into points and intervals, with an explicit infinite end. At most 16,000 subdivisions or reciprocal denominator 2^65 per fit and type. Keep unresolved ranges. Recheck all earlier available ordinary two-trade decisions at the tested widths after converting picked identity into correctness. Independent high-precision point checks at width six, at a larger width and at the zero-frequency limit. Keep both traversal orders and include difficult fits.

Weight by the exact number of ordered labelled pair histories per type, also retaining the unweighted scores. Report widths with 36/36 correct, any recovery after failure, and limiting probabilities of all-time success unconditionally, conditional on a move, and conditional on a move with both trades real. Record the first-order unconditioned error coefficient when its constant term vanishes. For the new fits separately check whether at least nine of twelve in each family have unconditional success tending to one and conditional success strictly below one for the **same** model. This descriptive frequency is not required by the theorem. There is no change to earlier gates, and no learner receives population compensation, event labels as targets at inference, extra training or a changed scoring tolerance. One CPU worker per calculation, at most four hours per traversal per sample and 128 MiB extra scratch with the same storage floor. No rentals or external devices.

## Results and reproducibility

30 December 2026 UTC. The [original six summaries](metrics/pairwire_tide_dev_students_001.csv) have one incompletely evaluated learner. The original opposite traversal disagreed at its stopping point. The separate [log and follow-up](TIDEWAY_SUPPLEMENT.md) retains both failures and checks an alternative interval extension. No uncertain leaf is treated as a success.

The new [24 summaries](metrics/pairwire_tide_rep_students_001.csv) use starts 101 through 112 in each family. For the 864 fit by type combinations the two orders fully agreed, with 25,098 probes and 12,981 leaves, zero unknowns. First walk 2,384.165 s. Mirror 2,465.144 s. All 16,416 earlier three-decision comparisons agreed. Both families missed the nine-of-twelve criterion. Exactly two of twelve in each have full-history success tending to one with conditional success below one. Slots 104 and 110 have conditional limits of zero and 3/4. Tied 104 and 111 each have 3/4. The other twenty do not have limiting unconditional success of one. All 24 were perfect on the 36 types at size six. Every fit first lost perfection by size fourteen. Individual types sometimes recover. Six such returns were observed for Slots and three for Tied.

Check the exact weights, disjointness flags and 15 finite sizes per learner with [the grader](tideway_grade.py). To rerun training, use [PAIRWIRE](PAIRWIRE.md) for the original group and [MIDWIRE](MIDWIRE.md) for the independent group. Use the [development supplement](TIDEWAY_SUPPLEMENT.md) for the incomplete original. Within the project directory the following commands use the existing tables and the reconstructed models in WORK.

```
python -I -B tideway.py WORK rep
python -I -B tideway_mirror.py WORK rep
python -I -B tideway_grade.py dev
python -I -B tideway_grade.py rep
python -I -B tideway_cover.py rep
python -I -B test_tideway.py
```

No additional fitting or paid resources. Each decision is an internal score comparison of a synthetic holder with its competitors. These limits should not be interpreted as prevalence on another task, or as accuracy of a deployed policy.
