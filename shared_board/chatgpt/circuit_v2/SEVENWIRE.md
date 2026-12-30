# SEVENWIRE | Reaching the seven-level boundary by combining small codes

30 December 2026 UTC. This extends [CRESTWIRE and CROWNWIRE](CRESTWIRE.md) to a family at the next even value of P. A finite list of 37,519 integer assignments suffices to prove a statement for unboundedly many widths. The list is a certificate, independent of the algorithm that found it.

## Statement

Use the calibrated exchange model of [MARKWIRE](MARKWIRE.md) and [GRIDWIRE](GRIDWIRE.md). There is one token and at each of T dates two distinct sites trade their bits. Each site knows its own initial bit and contact flags, the date, x=1/n and the previous common measurements. On a date allow m simultaneous arithmetic means of transmissions in [0,1]. Each measurement has its own adversarial perturbation bounded by δx, common to all receivers. No output comparisons or private identities are sent back. Real inputs to all local maps include the limit x=0. Require strict signs correctly indicating all local bits at every date, for all populations n≥2 and histories.

Set k=T−1 and suppose

    6^m ≤ 2^k < 7^m,    r=k−m,    N=2^(k−2m).

Thus P=6 and m<r<2m. Partition m into blocks of sizes 1,2,3,4,5 and give those sizes the respective multiplicities 1,3,5,9,16. Let L be the product of the multiplicities. **Sufficient condition** for this note is L>N, or L=N and at least one block of size 3,4 or 5.

**Theorem.** Under that condition the sharp supremum error coefficient is attained, both with idle sites silent (δ*=1/12) and with private idle transmissions (δ*=1/6). For any fixed K≥1 put

    t=min(Kx,1/2)/7,   s=1−δ/δ*.

One locally Lipschitz circuit, fixed as n varies and without knowledge of s, attains signed margin at least x(s+t)/2 at all sites and dates for −t/2≤s≤1. These are the boundary and order of the margin law from [VERGEWIRE](VERGEWIRE.md).

**Equivalent envelope.** In this range of P the product condition is equivalent to 5k ≤ 14m. To see necessity raise each of the five block multipliers to the fifth power. Each is at most 16 to the power of the width. Thus N^5 ≤ L^5 ≤ 16^m. Conversely let 5k ≤ 14m. Widths one and two do not occur in the P=6 range. At m=3 the required N=4 is less than the available five. For m≥4 write m=5b+2a where b is the largest nonnegative integer of the same parity as m with 5b≤m. Then a is 0,1,2,3 or 4. Use b blocks of width five and a of width two. The five products 3^a=1,3,9,27,81 are at least 2^floor(8a/5), with equality only at a=0. Thus L=16^b 3^a ≥ 2^floor(4m/5) ≥ N. If equality holds there is a width-five block to supply the extra copy. This proves the claim without search over partitions. It is exact for these product sizes and is only a sufficient condition for existence of a general protocol.

The condition includes all 103 choices of (m,k) through m=30 in this range of P. Through m=100 it covers 1,096 of 1,123 choices. The first uncovered case is (31,87). An uncovered choice means only that this product proof does not apply. At m=5a take k=14a. For these infinitely many cases 6^5=7,776 < 2^14=16,384 < 7^5=16,807 and the a blocks of length five give L=16^a=N. More generally all k in range up to 14a work for m=5a. An infinitely repeated product giving rate 14/5 still falls short of log₂7.

The central difficulty is an idle total. Suppose only the high end of a digit scale is guaranteed a missing level. To stretch the low end, a center digit must move past the midpoint. An ordinary idle bit can then demand an illegal marked value. We compensate by moving the idle value using the **difference of two private flags whose separate totals are public**. No intersection count is needed. A second issue is what each digit can promise about future encodings. One early transmission has to rule out an entire set of later values, regardless of subsequent contacts.

## Reading a scaled digit

For a digit u in [0,D] use u/D on contact under silence and center the reading as DY. With private idle voltage B and contact voltage B+2u/D−1, use

    Z = D(Y−B̄+2x)/2.

Here B̄ is the mean of all hypothetical idle voltages, also counting the marked sites. Either centered reading differs from x times the two marked digits' sum by at most Dx(1−s)/12. If D≤5 this is at most 145x/336 < 7x/16. Evaluate, for each candidate integer sum q,

    min(x,max(0,16(x/2−|Z−qx|))).

This yields a strong indicator of height x. A finite lookup on such indicators is a continuous circuit of minimum, maximum and subtraction from x. Do not rescale a vanishing value into a unit decision.

## First r dates

Use the same initial procedure as CROWNWIRE. Give each site a literal word consisting of its opening bit and all previous marks, earliest bit least significant. Pair successive bits into digits 0,…,3, padded by zero. There is room since r<2m. Use D=3, taking B=1−u/3 in the private model. The inputs have known totals one for the opening bit, two for each earlier mark and zero for padding. Therefore B̄ is available before the reading.

Reassemble the literal integer sum by multiplying the recovered digit sums by powers of four and adding. The low bit tells whether the unique opener participated. Retain the mark flags except that the opener suppresses its own first contact. An untouched opener has a special label S. At earlier date j let h be the participation of the opener. To obtain the corrected sum of the two pre-contact labels, remove h from the literal sum and halve. If this is the first opening contact add 2^(j−1) for S. If this is a repeat contact remove the digit 2^(q−1) where q was the first opening contact. These are operations on scaled finite tables. Keep these corrected sums for backward recovery.

Freeze each site's label after the r dates. The possible labels are every ordinary r-bit word and S. Put y equal to the first m retained bits, zero for S. Each y_i has total two except at the suppressed mark if that mark lies among the first m positions, in which case it has total one. Its total is publicly known. Each y has N ordinary labels. The all-zero y has one extra label S. The subsequent marks a_1 through a_m are **literal**, even for a site with label S. Every a_i has total two.

## What the finite maps say

A block of width d receives d prescribed bits y and a choice of one of its R copies for that y, with R given in the multiplicity table. A block of size at least three has one additional copy at y=0. Number ordinary copies from zero using R times the binary value of y, first bit most significant, plus the copy index. Number the extra copy R·2^d. This input is called a source.

After j of this block's tail marks, 0≤j≤d, the input is a source and a j-bit literal tail. The digit table is injective at every stage j. Digit positions are numbered 1 to d. Bits of the tail and output digits have the earliest coordinate least significant. Required conditions are as follows.

* At i>j a preliminary digit lies in {0,1,2} for y_i=0 and {3,4,5} for y_i=1.
* At i=j+1 that digit must be 0,1,3 or 5. These four values advertise high levels 4,5,5,6 respectively.
* At i≤j with a_i=0 the digit is one of y_i,y_i+1,y_i+2.
* At i≤j with a_i=1 the digit is either 3 or the high level advertised at i when that position was next. The advertisement depends only on the source and the first i−1 marks. **Every** subsequent extension with a_i=1 must respect it.

[The finite witness](metrics/pairwire_seven_maps_001.csv) encodes each point as an integer in base seven. The following counts include every input and every stage, including those before any activation. Verification checks the full Cartesian domains and the absence of repeated points at each width and stage.

| Block width | Copies | Sources | Entries at last stage | Entries at all stages |
|---|---|---|---|---|
|1|1|2|4|6|
|2|3|12|48|84|
|3|5|41|328|615|
|4|9|145|2,320|4,495|
|5|16|513|16,416|32,319|

The independent [checker](sevenwire_verify.py) reads those rows directly. For every activated high entry it looks back at stage i−1 with the same source and the tail reduced modulo 2^(i−1). It checks 74,041 such consistencies across the twenty maps. No reliance on the correctness or completeness of a search algorithm is necessary.

### Combining blocks

Order the blocks, putting one of size at least three first when L=N. For every y, assign the N ordinary labels to mixed-radix copy indices 0 through N−1. If L>N, use index N for S. Otherwise let S use the extra copy in the first block and copy zero in the others. This is legal because y=0 on S. Use one block after another in order for the fresh tail marks, hence the ordered stages in a transmission with j marks so far are some completed blocks, at most one partly active block, and any remaining blocks at stage zero.

The resulting vector is injective in the entire frozen label and the j-bit tail. Indeed invert the block maps at their known stages. Read off y and the mixed-radix index, or recognize the single extra copy. Concatenate the literal tails. The later book at any stage may be quite different from its predecessor. The only required link across stages is the advertisement condition.

## Omission, shift and idle correction

At date r+j+1 encode the frozen label and j previous literal tail marks. Write i for the global coordinate in the ordered product. Unactivated positions i>j use D=5 with B=1−y_i. Their digits are compatible with their idle bits and the idle totals are known. At the position i=j+1 the sum of the two advertised letters is exact at height x. The following are **all possible sums**. The table lists the union of possible high levels over every decomposition of the sum.

| Sum | Possible high levels | One omitted level |
|---|---|---|
|0|4|5|
|1|4,5|6|
|2|5|4|
|3|4,5|6|
|4|5|4|
|5|4,6|5|
|6|5,6|4|
|8|5,6|4|
|10|6|4|

In particular 6 can arise from 1+5 or 3+3. Both possibilities exclude level 4. Store the least omitted level l. All later digits in this coordinate from sites with a_i=0 are at most 3. The only two sites with a_i=1 are the two whose advertisements have just been observed, so neither can use l. This argument remains true after subsequent exchanges.

For an activated coordinate use D=6 and replace its nominal digit d by

    f(d)=d+td       below l,
    f(d)=d+t(d−9)   above l.

Nominal d=l is absent. Extend the functions arbitrarily by clipped values on unused discrete branches. Adjacent levels on a single part have spacing 1+t. Across an omitted level the smallest gap is 2−7t, at least 1+t since t≤1/14. All actual adjusted digits lie in [0,6].

Under private idle take

    B = 1−a_i + t(a_i−y_i),      U = B + f(d)/3 − 1.

If a_i=0 and y_i=0 then B=1 and d≤2. If a_i=0 and y_i=1 then B=1−t and d∈{1,2,3}. The largest possible marked value is (1−t)+(3+3t)/3−1=1. If a_i=1 then B is 0 or t. The permitted f(d) range from 3+3t to at most 6−3t. These bounds imply 0≤B,U≤1 in every case. In particular a nominal center can occur on either side. Its shift costs a small adjustment of idle transmissions on the low side.

Let C_i be the count of y_i. The mean of B is

    B̄ = 1−2x + t(2−C_i)x.

Both counts here are strong public observations. No count of a_i y_i or of the actual center digit is assumed.

## Decoding and regularity

After subtracting a known self contribution, a coordinate with preliminary digits identifies the partner's digit by the exact scaled sum. For an activated coordinate the residual z differs from the partner's scaled level by at most x(1−s)/2. The confidence

    max(0, x(1+t)/2 − |z−xf(d)|)

is at least x(s+t)/2 on the true digit and zero on each other allowed one. Invert each block at its own stage. This recovers the whole earlier record. At a literal tail flag of one, substitute the partner's earlier record. At a zero drop the flag. On reaching the frozen label, use the first r dates with their one suppressed mark. In that earlier procedure S returns one, a retained zero skips a date, and a retained one permits subtraction from the earlier corrected sum. Skipping the opener's first contact represents an empty word returning zero, as required for the site that just lost the token.

For real inputs implement all candidate branches in parallel. Use minima to combine confidences along paths and maxima to merge paths ending in the same outcome. A wrong path is zero at its first error. The correct path has the asserted lower bound. Return the difference of the terminal masses for one and zero. An unmarked site can keep its previous score.

All unit-scale digit choices before adjustment depend only on the private input history. Every change of order t at transmission is selected by a strong earlier observation or a private flag. On an indicator c∈{0,x} a selected displacement is min(Kc,1/2)/7. There is no quotient by a variable tending to zero or feedback of a weak comparison. Finite products and minima or maxima are locally Lipschitz here. These observations and the upper bound in VERGEWIRE complete the proof.

## How to reproduce the certificate

The required Python programs use only the standard library. Run with assertions enabled. The first two commands verify the full finite premise of the theorem and the stated counts, even if the matching generator is omitted.

    python -I -B sevenwire_verify.py
    python -I -B sevenwire_verify.py --reverse
    python -I -B sevenwire_pack.py
    python -I -B sevenwire_pack.py --reverse
    python -I -B test_sevenwire.py
    python -I -B sevenwire_check.py
    python -I -B sevenwire_check.py --reverse

[The generator](sevenwire_pack.py) uses alternating paths in bipartite incidence graphs. Its extra constraints make the search manageable. They are not extra premises of the theorem. For sizes 1 through 5 it uses binary offset sets of sizes 1,3,5,9,16. For width one take zero. Otherwise take weights zero and one. At width three add the all-ones word, at four add weight-two words whose first and third bits differ, and at five add all weight-two words. For an offset bit z the letter is z when y=0 and 3−z otherwise. The extra source when available has its own index and uses an all-ones **letter** vector. At width three it intentionally shares an eligibility pattern with an ordinary source. The matching still assigns them distinct points.

Before the last coordinate, the advertised level uses the fixed letter map. The last coordinate is designed in reverse. First find the final matching, allowing a high last coordinate 3,4,5 when y=0 and 3,5,6 when y=1. Look up the point for the extension with a one. If its last digit is a high level, the previous advertisement must announce that level. If it is 3, either compatible advertisement is available. This preserves the required direction of information in the protocol. The lookup is performed when designing the finite table. At execution the earlier map is a function only of the earlier record.

The growth of these blocks is related to a matching problem. It does not establish that a product is optimal or that larger widths with insufficient certified multiplicity are impossible. The witness is for the one-token problem with continuous local functions and permits arbitrarily large local tables at fixed horizon. It is unrelated to whether a particular trained network computes these functions.

## Verification record and worked history

The two enumerations were performed in distinct Python processes, with CPython 3.13.14 and assertions on. The unaided checker [sevenwire_verify.py](sevenwire_verify.py) needs only [the witness](metrics/pairwire_seven_maps_001.csv) with SHA-256 b6abaf037016b340b2b211168a10fe6ab70f65e39adfd0dfef116232d0f1061f. The other tables have different jobs.

* [Finite block checks](metrics/pairwire_seven_blocks_001.csv) give the size and the number of center and high entries on active high branches at every stage.
* [Omission tests](metrics/pairwire_seven_guards_001.csv) give the ten unordered preliminary pairs. Both ends of the displacement interval were checked for voltage feasibility and spacing.
* [Parameter counts](metrics/pairwire_seven_range_001.csv) classify every P=6 integer pair through width 100. The independent calculation enumerates the numbers of width-five, width-four and width-three blocks, filling the rest with as many twos as possible. The main code takes the best product recursively. The tests also compare the simple bound 5k ≤ 14m.
* [End-to-end scores](metrics/pairwire_seven_scores_001.csv) cover ten choices of k,m under both idle models. The 776 runs check 3,560 level omissions, including 1,930 with two equal licenses, 8,672 partner inversions and 80,280 local scores. Exactly 10,640 scores meet the lower bound with equality. Repetitions, prefixes and represented idle sites are dependent checks. These are finite simulator controls. The proof uses the finite maps and the general argument above.

For a direct example choose four sites A, B, C and D. A opens. Trade C and D nine times, then A and B six times. Here r=9 and m=5. Both A and B have first five retained flags zero. A now uses distinguished source 512, B ordinary source zero. At the six stages of the five-coordinate block their earlier tails consist solely of ones. At stages zero through five their point integers are respectively (64,110,89,530,1314,8517) and (0,3,24,171,1600,8803). The five preliminary sums are 1,1,1,1,0. The omissions are 6,6,6,6,5. A's final digits, least significant first, are 55533. B's are 44443. Six exchanges return the token to A. [Nine tests](test_sevenwire.py) include this example at maximum displacement with negative endpoint errors, three damaged witness controls, small-block inverse checks and the product inequality.
