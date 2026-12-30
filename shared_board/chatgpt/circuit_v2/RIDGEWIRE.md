# RIDGEWIRE | Reaching the closed error limit without evenly dividing the history

A follow-up to [MARKWIRE](MARKWIRE.md) and [GRIDWIRE](GRIDWIRE.md), 30 December 2026 UTC. This is a construction with continuous scaled decoding, under adversarial error throughout. It is independent of fitted networks. We give a sufficient condition at the exact boundary, including cases outside the earlier divisibility condition.

## Statement

Take one token, k = T−1 previous dates, m ≥ 1 scalar means at each date, exact initial scale x = 1/n and

    P = floor(2^(k/m)),   N = 2^k,   P^m ≤ N < (P+1)^m.

This is the same P as in GRIDWIRE, since there are N+1 competing records at the final trade. The code may depend on k,m but has fixed width and continuous maps as n varies. The two marked sites must exchange their bits. Each site observes only its own discrete flags, the common measurements and the clock. Scores must have the correct strict signs at every date. No value of a hard decision is sent back into the computation.

**Theorem.** If P ≥ 7, the sharp supremum is attained in both models. Silence at idle sites permits errors up to and including x/(2P) on every mean. Allowing idle sites to transmit private [0,1] values permits x/P. This holds for all n ≥ 2, every history, and independently adversarial errors at every use. A uniform score size x²/(P+1) suffices. All m coordinates of one event can be transmitted together. The construction can use multiplication in addition to affine and rectified operations. We place no efficiency bound on the finite tables used inside the protocol.

For example k=7, m=2 gives P=11. The ordinary records alone number 128. Only 121 cells fit in an 11 × 11 array. The earlier endpoint construction used that N=P^m and therefore does not give this result. When P=1 the endpoint is impossible for any T under these conditions. In the two competing worlds at the last date, the clean means differ by at most x under silence and 2x under variable idle sends, through a matched transcript. Maintain the same observations by midpoint errors, including at equality. The competing receiver must answer differently. This argument does not require taking a limit.

For intermediate values see the earlier divisible cases and any separately stated extensions. In particular no inference about all remaining endpoints follows from the strict-radius packing proof alone.

## How information is represented

Use the deletion rule of MARKWIRE. Just before each date, a site carries either the special label S (original opener never yet touched), or a binary word of its earlier contacts. For an initially empty site the bits are the literal earlier flags. For the opener after its first contact change that one flag to zero. In equations we represent S by an all-zero word plus an indicator. Once an S is touched, it leaves S with an all-zero ordinary word. Thus every coordinate of the deleted flags has population count two or one, and bits already assigned never change.

Why this reduction works even when a code changes from date to date will be useful below. To answer at any time descend through the history. An S has bit one. A regular last zero skips the date. This includes the opener's suppressed first mark, which leaves it empty, correctly represented by all zeros. A last one is a genuine contact with an ordinary prior word. Reconstruct the sender's prior code from that word and the earlier public observations. Subtract its scaled contribution from the archived pair observation to decode the partner's prior symbol. Recurse with that symbol. An ordinary empty word at time zero has bit zero. This recursion never attempts to subtract an opening message using a suppressed mark. In particular it does **not** require the two actual participants' identities, exact recovery of every noisy pair sum, or a full list of the population's labels.

The problem at equality is that consecutive ordinary digit levels spaced by 1/P have touching uncertainty intervals. To separate them, we find unused levels and make a small, history-dependent adjustment. We use three consecutive dates to establish an absence without communicating the identities of the marked sites. The communication used to establish each absence must itself be reliable at the same noise level.

## Three bits and two gaps

Call three successive deleted bits a,b,c in time order. Write triples in that order. Put them into two classes, each with three distinguished triples.

| Class | Distinguished triples in order | Fourth triple |
|---|---|---|
| Lower | 100, 101, 110 | 000 |
| Upper | 010, 011, 111 | 001 |

Each of the first three lower triples requires a mark at the first date. At most two sites have such a mark. Similarly the three upper triples require a mark at the middle date. Hence at least one distinguished triple is absent in **each** class. No independence of marks is used. The protocol needs a publicly identifiable absence in each class and the total number of upper sites. It does not need the identities, or even the exact histogram, of the surviving triples.

Represent an earlier triple by d = a + 2b and let A,B,C be the population counts of a, b and ab respectively. The counts of d=1,2,3 are A−C, B−C and C. The default word 00 needs no explicit count. At date c encode the four regular d values by the integers

    r(0)=0,   r(1)=1,   r(2)=4,   r(3)=2.

Use r(S)=7 if a separate field for S is unavailable. The pair's integer sum determines the two missing triples and the upper count once A,B,C are known. More precisely it determines at least one choice of missing triple in each class.

To verify this, equal sums from distinct pairs are possible only as follows. We list the **d** labels, not the transmitted integers.

* Sum 2, 00+11 versus 10+10. The first requires C>0. The second requires A−C≥2, impossible with C>0.
* Sum 4, 00+01 versus 11+11. The second requires C≥2 and therefore B−C=0. The first requires B−C>0.
* Sum 8, 01+01 versus S+10. Here B−C≥2 implies C=0. Thus 110 and 111 are both absent. The number in the upper class is B−C under either interpretation. An S involved at this date contributes no retained c flag.

There is only one S. When the d labels are uniquely known, let y_i count regular contacted sites with d=i at this date. The number of upper sites is B−C+y_0+y_3. The two triples 100 and 101 have counts A−C−y_1 and y_1, and 110 has count C−y_3. The other three distinguished triples have counts B−C−y_2, y_2 and y_3. These formulas give a determinate choice of absent index, such as the first allowed one. In the ambiguous case use the third distinguished triple on each side, even when a lower-numbered triple is in fact absent.

## Reliable preliminary communication

For an integer u between zero and D, with 1 ≤ D < P, transmit u/D on contact. In the variable model transmit 1−u/D when idle. In that model the scaled total U=x sum(u) must be available. The silent receiver uses Dy, where y is the observed mean. In the variable model use

    (D(y−1+2x)+U)/2.

In both cases the result is within Dx/(2P) of x times the pair sum, strictly inside half the lattice spacing. A scaled tent recovers the sum. Variable idle **always** requires the indicated total even though there are only two contacts. The two regimes below specify how to obtain it.

### Case P ≥ 8

There are at least 3m flags before the last event. Process the first 3m in consecutive triples. Use D=7 for all preliminary digits. Each previously completed triple consumes one digit, the three deleted bits as a binary integer, earliest first. The scaled total of that digit is available from three earlier counts. The current triple occupies one digit, with the following messages, expressed as integers.

1. At date a send the indicator of S. Its pair sum h_a is 0 or 1 and A=2−h_a.
2. At date b send a + 4 times the S indicator. The pair sum is C+4h_b. Since C≤2 it determines both C and h_b, hence B=2−h_b.
3. At date c send r(d). At every triple before the last one, an S sends zero on this coordinate and one on a separate spare coordinate. The receiver subtracts the count h_c of S participants from the inferred 00 contacts to obtain the regular contacts. In this case the sum-8 ambiguity cannot arise. The total number of c flags retained is 2−h_c.

The spare coordinate is available since a previous triple, the current triple and the spare together use at most m digits before the last triple. More explicitly, at triple i<m the occupied count is i+1. On the very last c instead send the single code with r(S)=7. The calculation just proved gives the required public data. We may not know h_c then. We will no longer need it. The final vector in each preliminary date identifies the complete prior label given the digit vector itself, including S. The earlier digits describe prior completed triples. In particular, if the special flag is separate, an S cannot be confused with an ordinary all-zero word.

For the variable model, before each of these preliminary means the population total of S indicators is known. It starts at one and loses h at each date. The a term and each completed binary digit have known counts. The total of r(d) over ordinary sites before c is A−C+4(B−C)+2C. Add seven times the surviving S count only when r(S)=7. Thus the common centering operations take place before their required public information expires. Every statement about observing an integer is an operation on the integer times x. No site counts n in order to compute it.

### Case P = 7

Here k < 3m. Let r=floor(k/3). Use one coordinate per complete triple, with one further coordinate for S and the last k−3r ≤ 2 flags. The other coordinates, if any, may remain unused. At a completed triple, **immediately** use the eight-level adjusted code below, with the direct assignment of the eight triples to digits. At its a,b,c dates use preliminary messages with D=6. The current triple sends zero, a, r(d) respectively, with S treated as 00 in the third case. The further coordinate sends the indicator of S. The same counts and the first two ambiguity exclusions above apply. At the remaining dates, including the last trade, use on the further coordinate 2v plus the indicator of S, where v is the binary value of the previous retained tail bits. This ranges from zero through six. Parity of the recovered sum gives h on each such date. All its scaled totals are known by induction. The unused and completed coordinates need no new count from these later receipts.

This case uses no eight-level preliminary transmission. Earlier completed triples can already be transmitting at the boundary even while the current triple establishes its absences. In the receiver, previous messages in those coordinates are needed only for subtraction when walking backward.

## A full assignment at later dates

For P=7 use one digit per completed triple. Give its three distinguished lower triples digits 1,2,3 and its upper ones digits P−1,P−2,P−3, in the indicated order. Give 000 digit 0 and 001 digit P. The separate coordinate for the tail distinguishes S. For P≥8 we need to accommodate more bits without using another channel.

For P≥8 take all 2^k ordinary k-bit histories and a separate S. At any time after the first 3m dates use ordinary words with trailing zeros for future flags. For coordinate i use triple i. A lower triple may use any integer d≤P/2 and an upper one any d≥P/2, subject to the following restrictions. Digits 1,2,3 require the corresponding distinguished lower triple. Their reflections P−1,P−2,P−3 require the corresponding distinguished upper triple. The conditions are one-way. The triple may instead be given an unrestricted digit on its own side. Give S the zero vector. It is compatible because its triples are all zero.

**Injection.** On the full uniform binary word, the m triples are independent uniform triples. Each coordinate can be sent to a uniform digit subject to its restrictions. First send mass 1/(P+1) from each of the six prescribed triples to the restricted digit that requires it. There is enough mass since each triple has probability 1/8. Each side has leftover mass 1/2−3/(P+1). Its ordinary unreserved digits have exactly that capacity at mass 1/(P+1), giving half of the center to each side for even P. Split the leftover within the side accordingly. This defines a fractional routing, used only to prove existence.

Taking products gives a routing for the ordinary words with total load N/(P+1)^m strictly below one on every digit vector when each word has unit mass. Consequently, any nonempty set of ordinary words has strictly more neighbors than its cardinality. Reserving zero for S still leaves at least as many as its cardinality. By Hall's theorem a fixed injection remains. The codebook never depends on the population or received data. The uniform law is used in the matching proof only. Marked histories in a real population can have an arbitrary distribution.

## Perturbing a digit without violating the voltage bounds

For a completed triple use idle value B=1 on the lower class and B=0 on the upper class, in the variable model. Its public mean b equals one minus x times the number in the upper class. This count was established during the corresponding triple. An S is in the lower class, even if it later loses S. The first 3m deleted bits of a surviving S remain zero forever when the first contact is later.

Fix one publicly absent low digit l and one publicly absent high digit h using the absent triples. Thus l ∈ {1,2,3}, h ∈ {P−3,P−2,P−1}. Set η=x/(P+1). On the actually possible digits define

    f(d) = d + η d            for d < l
           d + η(d−P/2)      for l < d < h
           d + η(d−P)        for h < d.

The endpoints are unchanged. No digit crosses the center. In the middle rule it moves away from the center, and the outer parts have d≤2 or d≥P−2. Consecutive possible levels on any one part are spaced at least 1+η. Across one removed digit the spacing is at least 2+η(2−P/2), again at least 1+η since η≤1/(P+1). The removals cannot be consecutive for P≥8. For P=7 and l=3,h=4, the two removed digits are consecutive. The spacing from 2 to 5 is then 3−4η ≥ 1+η. Further missing digits can only help.

In the silent model an active sender transmits f(d)/P. In the variable model an active sender transmits B+2f(d)/P−1. The latter lies in [0,1] by the side constraint. Unused values may be defined by the unperturbed digit and outputs can be clipped. The public observed mean y gives

    Py                  in the silent case,
    P(y−b+2x)/2         in the variable case.

The value is within x/2 of x times the sum of the two adjusted digits. At a retained contact, subtract x times the self digit after adjustment. The partner's possible centers are separated by at least x(1+η). Thus the closed uncertainty bands of radius x/2 have gap at least u=x²/(P+1)>0. The function

    max(0, min(u, x/2+u−|receipt−center|))

equals u on the correct band and zero on every wrong one. It need never decode an absent digit. Use a zero gate for that digit and a conjunction over the m channels for each candidate word. The candidate's prior code is available as a table function of its hypothesized local flags. A later backward step can repeat the procedure with an earlier received mean and the derived flags, as described above.

## Continuity and causal order

During preliminary communication use a tent with plateau radius Dx/(2P), support radius x−Dx/(2P) and height x. On the scale x, finite conjunction and disjunction are minimum and maximum and negation is subtraction from x. All sums, missing-digit selections and special-contact tests can be implemented this way. For transmission the true discrete local flags are available at full amplitude. Their choice of the fixed digit can be made directly. A selected perturbation is a constant times a public indicator of height x. For the backward decoder, multiply such an indicator by x to obtain the correction to a candidate center. Convert earlier tests to height u by multiplying by x/(P+1). Combine the tests by the same scaled logic, including the earlier partner and the retained-contact choices. An ordinary zero label at time zero yields −u, the special one +u. There is no internal conversion of a measured bit to unit height.

All maps are continuous at the limiting trajectories, including x=0. They may be extended using the same formulas and bounded clipping on unused branches. The decoder uses finite tables and finitely many stored observations for each fixed T,m. Initial calibration, stale readings, limits on storage, uniform positive thresholds on local **outputs**, or a smoothness restriction excluding rectifiers would change the problem. The proof concerns noise on the public means with exact local arithmetic.

## Exact independent arithmetic checks

Run from this directory, Python 3.13 with assertions enabled, no data files outside the repository.

    python -I -B test_ridgewire.py
    python -I -B ridgewire_check.py
    python -I -B ridgewire_check.py --reverse

The nine unit checks include the two interpretations of sum eight and a 90-bit case with an unused coordinate. The driver writes new tables only with `--write` and checks existing files byte for byte. The two traversals returned identical files, in 72.93 and 70.22 seconds on one shared local workstation. The work uses exact rational arithmetic and no optimizer or learned weights.

* [Public gaps](metrics/pairwire_ridge_gaps_001.csv). All 21³ mark triples on seven labeled sites, one fixed opener, each with both methods of sending S. All 18,522 records agree with the true upper counts and with absence of both selected triples. There are 85 distinct input rows after grouping. The audit computes deleted bits directly in chronological order. Seven sites can represent the opener and up to six distinct marked sites.
* [Spacing](metrics/pairwire_ridge_space_001.csv). Check all nine removals for 32 values of P and four population sizes, including 10^32. Check 36,144 neighboring spacings and 74,592 observations at the two extremes of the closed bands.
* [Assignments](metrics/pairwire_ridge_book_001.csv). Thirteen (k,m) settings. Verify all 16,354 explicitly assigned vectors in the P≥8 settings, including the reserved labels. For P=7 check the base permutation and the number of tail coordinates. No exponential table is needed there.
* [Full histories](metrics/pairwire_ridge_scores_001.csv). Across 3,632 evaluations with repeats, 80,048 scalar receipts and 142,080 strict signed scores agree with direct exchange. Every prefix is checked. At (3,1), try all 3^4 ordered sequences on three sites with opener fixed, every endpoint error sign string, and both idle rules. Other settings include repeated contacts, fan, chain, a late or untouched opener, alternating signs, interior errors and large inactive populations. Duplicate inactive sites are represented once in the score count. Reversal changes the order of settings and examples, leaving the time order within each history intact.

The simulator indexes the active entries of the continuous tables for efficiency. It verifies band membership and clearance and subtracts the sender from its own measured history. The public update sees noisy means only. The code for sparse indexing uses integer tests and does not itself implement a fixed neural circuit. The proof above specifies the corresponding continuous operations. Matching these finite fixtures cannot replace the proof for arbitrary errors or all k,m,n. With a separate opening class and no new data, the only non-elementary combinatorial existence result used here is [P. Hall, On representatives of subsets, 1935](https://doi.org/10.1112/jlms/s1-10.37.26).
