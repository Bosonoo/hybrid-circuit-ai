# PAIRWIRE | When only the last winner matters

30 December 2026 UTC. The [feedback comparison](PAIRWIRE_FEEDBACK.md) requires a correct new bit at every site. A local score can be easier. With two marked sites, an unmarked holder can score three, a marked holder zero, a marked empty site one and an unmarked empty site zero. This needs **no** communication to identify the unique winner after one trade. If the holder was unmarked it wins. Otherwise the other marked site wins. Nobody is told the winner, so this by itself gives no way to compute the rankings for a later trade.

Take exactly two successive real exchanges with a single initial holder, n ≥ 4, unique site names, hidden weights from [1,R] and the other [original restrictions](PAIRWIRE_ORDER.md). Require the right site to have the uniquely largest local score only at the end of both exchanges. Count d transmissions **in total**, according to any fixed division between the events. Either event may have no broadcasts. Sites learn their marks at the corresponding event. They may remember previous marks, their original bit, their identity, public constants and the corrupted transcript. The score may always depend on the transcript.

* At 2e ≥ G=2R/(n+2R−2) no finite d suffices, including with feedback. The [disjoint exchanges](PAIRWIRE_ORDER.md) already give the contradiction.
* At R>1 and T ≤ 2e < G, with T from that same note, the minimum d for rules whose sends are independent of received values **through both exchanges** is exactly d₀(n), the first length whose largest binomial coefficient is at least n. This holds even if the two pairs are promised to be disjoint.
* For fixed R>1 and n ≥ 100R in the band G−R(R−1)/(2n²) ≤ 2e < G, the interactive minimum d on **all** two-trade histories has order log n / log log n. In the notation of the [proof](PAIRWIRE_FEEDBACK.md) its bounds are

      log((n−1)/4) / log K   ≤   d   ≤   2 ceil(log base q of n)+1.

Here feedback includes use of readings from the earlier trade. With equal numbers of transmissions per event, half each lower bound rounded up is necessary and half the stated construction length rounded up suffices. A protocol may delay exchanges of information about the first pair until after the second marks are visible.

## Attainment and the effect of a delay

Apply either first-event local-recovery code, keeping the first inputs until the last of the d readings. Compute the first trade's bits, then use the no-communication ranking rule on those bits and the second marks. This works for any fixed division. It gives the stated upper bounds, including when the first holder trades twice, and the same largest tolerable radius as for local restoration. It does not maintain every local bit after the second trade, nor does it claim a twofold saving per exchange on longer histories.

## Noninteractive converse using only disjoint pairs

Call a column heavy for a site if its weight exceeds λ from the proof of T. Write Sᵢ and Uᵢ for the heavy columns of an initially empty site i when marked only in the first or only in the second exchange respectively. During the first trade its future mark is unknown. This restriction can be relaxed for the lower bound. For an ordered tuple of distinct sites i,p,z,f consider the following histories.

| History | Opening | First | Second | Winner |
|---|---|---|---|---|
| L | p | i,p | z,f | i |
| M | z | i,z | p,f | i |
| N | z | i,p | z,f | f |

Compare L with N, then M with N. At i and f the entire local input sequences must agree across worlds, apart from possible differences in what they hear. If all clean readings differed by at most 2e, common midpoints would prevent the required strict reversal of score order. Thus each comparison needs a column whose clean means differ by more than 2e. Only p and z can behave differently. By the heavy-column inequality, both i and f must be light, with p and z both heavy on at least one side of each comparison. In particular each of the following sets must be nonempty.

    (Sₚ ∪ U_z) outside (Sᵢ ∪ U_f),     for L against N
    (Sₚ ∪ Uₚ) outside (Sᵢ ∪ U_f),     for M against N

If Sₚ ⊆ Sᵢ the first condition forces the n−2 sets U_z restricted to columns outside Sᵢ, for all z outside {i,p}, to be mutually incomparable. Indeed for each z and every different f among them one needs a column in U_z but outside U_f. So d−|Sᵢ| ≥ d₀(n−2).

Suppose d < d₀(n). There must be a containment by Sperner's theorem. For n ≥ 5, d₀(n−2) ≥ d₀(n)−1. This follows because consecutive maxima of binomial coefficients grow by at least two starting with the move from length three to four. Thus every containing set Sᵢ is empty.

For n=4, pad to d=3 columns. A containing Sᵢ has size at most one. If it has size one, U_z and U_f occupy opposite singletons outside Sᵢ. The second condition above forces Uₚ to occupy both those columns, by interchanging z and f. Now Sᵢ ∪ Uₚ is all columns. The first condition for the ordered tuple i,z,f,p is impossible. Thus again every containing Sᵢ is empty.

As one empty set exists, every Sᵢ contains an empty set at some other site or is itself empty. Hence all Sᵢ are empty. Now the first condition forces all n sets U_z to be mutually incomparable, violating d < d₀(n). This proves the exact claim.

## Feedback converse by appending a virtual exchange

Reserve any one site f as an initially empty unmarked spectator in the first event. On the other n−1 sites let the first marked pair and holder h be arbitrary. Set the second marked pair to **h,f**, writing h for the original holder irrespective of where the record is now. Every site can generate its own second mark from its original input. The second marks carry no new information. This selects a subfamily of admissible histories in the unrestricted problem.

After the two trades, an originally empty first participant i sees only two possibilities. If its first partner was the original holder the terminal winner is i, otherwise the winner is f. Site i can compute the score of f exactly, since f's identity, initial empty status, two marks and the received transcript are known. This comparison decodes its local bit after the first event. The other necessary bits, those at the original holder if marked and the unmarked sites, require no comparison. We thus have a one-event local recovery protocol on n−1 sites with one known extra sender and normalization still over n sites.

The [diameter proof](PAIRWIRE_FEEDBACK.md) applies throughout this subfamily. The contribution of f is part of the common outside weights and mean. On any shared transcript prefix, each other site's behavior is determined by identity and original local status. This holds even for later broadcasts, since only original holders receive a second mark among the data sites. The induction starts with n−1 eligible sites. If n−1 > 4 K^d it ends with a set of at least five and forces different bits at the same receiver on an identical transcript. This is a contradiction. This particular proof uses a repeat participant on some histories. No interactive count for a promise of disjoint trades alone is inferred.

## Finite checks

[Source](pairwire_terminal.py), standard library. Independent traversals matched in 27.1708 and 28.5604 CPU wall seconds. The checks came after the arguments.

* [Terminal scores](metrics/pairwire_terminal_scores_001.csv) after one recovery and one comparison. All 719,615 histories for n=4 through 16 pass the structural check, including 519,792 with disjoint pairs. On every marked empty receiver the largest inspected number of active senders in the constructive code is zero or two as required.
* [Local input pairs](metrics/pairwire_terminal_histories_001.csv) verify the two noninteractive witnesses and the shared-participant witness on 72,072 ordered tuples per type for n=4 through 14. The virtual event reduction covers 44,220 placements including the choice of spectator, with 80,256 required rank comparisons.
* [Shorter schedules](metrics/pairwire_terminal_cover_001.csv) for n=4,5. Enumerate all 4^n column assignments to the two empty-site weight indicators and record which conditions they can cover. Of these, 114 and 665 distinct coverage masks are inclusion maximal. Subsets of size at most three exhaust 247,019 and 49,013,825 nonempty possibilities respectively, none meeting all conditions. The four-column witness covers them. This checks necessary conditions only. It does not search arbitrary interactive functions.

    python -I -B pairwire_terminal.py
    python -I -B pairwire_terminal.py --reverse
