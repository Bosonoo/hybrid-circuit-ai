# PAIRWIRE | Adaptive normalizers when only the winner matters

30 December 2026 UTC. This extends [Section 4 of the earlier proof](PAIRWIRE_PROOF.md) under the same anonymity assumption. The earlier necessity argument uses a site's ability to recover its own bit, although the trained policies need only have their highest score at the holder. This note removes that requirement. The result is analytic. It does not use, select or modify any fit.

## Result

Let n ≥ 4. Start one record at exactly one of n sites. Each site knows its own opening bit and marks. All use the same local deterministic rules, know the public constants, and have the same initialization at identical bits. There is no separately known site identity, start address, list of participants, external clock signal encoding the answer or other information channel. The rules can depend on the whole local history, including earlier received values. At each of a fixed positive number of communications per exchange, each site sends a message in [0,1] and a weight in [1,R], R ≥ 1. Only the normalized weighted mean corrupted by a common error of at most e in absolute value is broadcast. Weights and their sum are unobserved. Broadcasts are over all sites. An event has two marked sites. A real event swaps their records. A publicly indicated inactive event preserves every bit.

Define

    f(x) = (R+2x)/(R+2x+n−3) − x/(R+x+n−2)
    J = max f(x) over 1 ≤ x ≤ R.

A unique largest local score at the right holder for every history is achievable if and only if **2e < J**. Ties fail. The maximum is as given in the [original formula](PAIRWIRE_PROOF.md). The same radius applies if the output is required only at the end of two consecutive real exchanges. One broadcast suffices strictly inside the threshold. No finite number of interactive broadcasts helps at equality.

## Lower bound on required separation

Start the record at A in the left world and B in the right. First trade A with C. Next trade B with F. All four sites differ. The end holders must be C and F respectively. If the complete received histories coincide, each of C and F has identical local information across worlds. Their scores must therefore have the same ordering across worlds, an impossibility. This step uses only ranking.

Consider any broadcast at either event conditional on a common corrupted history. Split the sites according to their **original** status and mark history. Allowing extra splits can only increase the maximum difference of clean means.

| Class | Left count | Right count |
|---|---:|---:|
| Original holder A | 1 | 0 |
| Original holder B | 0 | 1 |
| Originally empty among A,C | 1 | 2 |
| Originally empty among B,F | 2 | 1 |
| Others | n−4 | n−4 |

Every site in a row has the same history across its occurrences in these worlds. Indeed, its initial bit and all its local marks agree, and the received values agree by induction. The rows are allowed to send different messages even at the first event, where the last two rows actually agree. This relaxation is used only for a bound.

For any fixed weights, the clean means are expectations under the two normalized class laws. Their maximum difference over messages in [0,1] is the sum of positive differences of class probabilities. Its negative is attained by the complementary messages. To maximize left minus right the two original holders can send one and zero respectively. Raising both their weights to R can only increase the separation because the former occurs only in the left mean and the latter only in the right mean.

Write x and y for weights of the next two rows and h for the total weight of the final row. By exchanging the worlds and the names of the two pairs, and complementing the messages, assume x ≥ y. This symmetry is of the relaxed optimization, with five unconstrained message values. No change in event order is needed. Put

    C = R+x+2y+h,    D = R+2x+y+h.

Here C,D denote the two denominators. Then 1 ≤ D/C < 3/2, since x ≤ R and y > 0. The third row has less probability on the left, the fourth more, and the last at least as much. Hence the maximum difference is

    H(x,y,h) = (R+2x)/D − x/C.

It decreases with h, since (R+2x)C² > xD². Thus take h=n−4, also correct when there is no last row.

It remains to show that the smaller weight y can be set to 1. The derivatives at fixed h are

    ∂H/∂y = 2x/C² − (R+2x)/D²
    ∂H/∂x = 2(y+h)/D² − (R+2y+h)/C².

Suppose y > 1 at a maximum. If the y derivative is negative, decrease y a little. Otherwise

    (D/C)² ≥ (R+2x)/(2x) ≥ 3/2.

This implies x > y. It also implies h < 3R, since for h ≥ 3R we have D/C = 1+(x−y)/C ≤ 1+R/(2R+h) ≤ 6/5. It follows that 2(y+h)/(R+2y+h) < 3/2, so the x derivative is negative. Decreasing x a little now increases H while keeping x ≥ y. Thus no maximum has y > 1.

Substituting y=1 and h=n−4 gives f(x). Consequently the separation of clean means at every broadcast on this common history is at most J, regardless of when the local weights were chosen. If 2e ≥ J, send the midpoint of the two clean means. Its errors in the two worlds each satisfy the bound and maintain the induction. The final score contradiction follows. The argument constructs two valid error sequences for the known protocol. It does not require randomness or probabilistic independence.

## Attainment

For a maximizing x, use weight R at a holder, x for a marked empty site and 1 for an unmarked empty site. Send one precisely when the current bit equals the current mark. If the holder is marked the clean value is (R+n−2)/(R+x+n−2). Otherwise it is (n−3)/(R+2x+n−3). Their gap equals f(x). When 2e < J all sites distinguish the cases at the midpoint. Flip both marked bits on a real trade only if the holder is marked. The representation is now exact again, so use the bit itself as the score and iterate.

There is no conflict between the upper and lower arguments using different meanings of holder. The converse uses the original bit and never assumes that the current bit is available. The construction maintains it. If the exact total weight were also observable, even a tiny allowed departure from equal weights would permit the marked holder alone to change the denominator. That different channel can solve the problem despite arbitrary errors in the reported mean. The present threshold requires a hidden denominator. It does not cover unique site identifiers, private extra links, an unbounded message range or disclosure of the winner to the senders.

## Integer checks

[Five-class enumeration](pairwire_rank.py). [348 settings](metrics/pairwire_adaptive_rank_001.csv) with n from 4 to 32 and integer R from 1 to 12. At each point compare all R⁵ integer weights, optimizing the messages exactly by the signs of the five differences of class probabilities. Total 18,290,532. When n ≤ 10 and R ≤ 6 also compute all 32 binary patterns by direct substitution, 2,733,024 evaluations. In every case the best integer gap agreed with maximizing f over integer x. In 242 settings it attained the continuous optimum. The other 106 have a gap. Comparisons with square roots use rational signs and squared rational inequalities. For example, the best integer gap for n=12 and R=4 is 113/323. Counts include equivalent assignments when the last category has zero multiplicity. All reported gaps must be halved to get radii.

The derivative test checks an additional 310,023 ordered points including 15,238 where just decreasing y is inconclusive. Both traversal orders verified the same file (13.2773 and 13.8176 seconds locally). These finite checks aid fault detection. They are not the proof.

    python -I -B pairwire_rank.py
    python -I -B pairwire_rank.py --reverse
