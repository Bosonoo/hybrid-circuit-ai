# GRIDWIRE | All channels benefit from private unmarked signals

30 December 2026 UTC. A follow-up to [MARKWIRE](MARKWIRE.md). The earlier all-channel sharp result assumed silent or common unmarked transmissions. The earlier exact gain from varying those transmissions was for one scalar. This note extends the factor of two to **every fixed positive number of simultaneous or sequential measurements per exchange**. It also settles attainability at the boundary for one token when the previous flags divide evenly among the channels, including all scalar horizons from two onwards.

## Main assertion

Retain the assumptions of MARKWIRE, including exact opening scale x=1/n, uniformly fixed continuous maps, additive common errors with absolute value at most δx on each use and one token. Let T,m be positive. Use m readings per trade. Write k=T−1, Q=2^k+1 and P=min{p≥1 : (p+1)^m≥Q}. Require correct local signs just after T or, more strongly, after every trade.

* With arbitrary unmarked transmissions in [0,1], the supremum common radius is **1/P**. This is exactly twice that for a fixed common baseline. No feedback among the m coordinates is needed.
* For binary records and any fixed number of opening ones at least two, the same statement holds with Q=2^T. The scale is obtained by dividing the opening mean by the known count.
* With one token, T≥2 and m dividing T−1 the exact endpoint is **attainable** in both the silent and the variable unmarked models. This uses a terminal score of scale x². For T=1 and arbitrary m neither endpoint is attainable.

The converses for strict inequalities follow from the last-trade packing in MARKWIRE. A common transcript there is coupled coordinate by coordinate, so this argument permits adaptation. With constant widths the last event maximizes the packing number. We do not settle all nonconstant schedules or boundary cases.

## How to encode an increment

Let B be the vector sent if idle, with each coordinate zero or one. Let z be a label in {0,...,P}^m with z_i≤P/2 if B_i=1 and z_i≥P/2 if B_i=0. Send

    B + (2z/P − 1)

when marked. Each coordinate lies in [0,1]. Suppose the scaled population sum of B, called b, is known. There are exactly two marked sites. If y is received, then

    P(y−b+2x)/2 = x(z_1+z_2) + error of magnitude ≤ Pδx/2

coordinatewise, where z_1,z_2 now denote the two whole labels. Thus for δ<1/P the digit sums are available exactly in units of x. Each decoder can use the clipped tents of MARKWIRE, with radius parameter Pδ/2. A participant knowing its own word can subtract to obtain its partner. Multiple candidate words and subsequent subtractions can be handled by finite one-hot tables at scale x. The new issue is choosing labels with idle sums computable from public information.

## A balanced assignment

Fix m≥1. Call the 2^m choices of B signs. A digit exactly at the center is compatible with both signs in its coordinate. Suppose a set of grid points is unchanged by every reflection z_i↦P−z_i. If it contains at least h·2^m points, we can assign h different compatible points per sign with no reuse. Indeed split each point equally among all its compatible signs. By reflection symmetry every sign receives the same mass. Any a signs have at least ah distinct neighbors. Match h copies of each sign to distinct neighbors by [Hall's theorem](https://doi.org/10.1112/jlms/s1-10.37.26). This fractional proof is only for existence. The codebook is fixed in advance.

### Last trade

If k≥m, use the first m mark bits of an **initially empty** site as its idle vector. There are h=2^(k−m) earlier mark words per sign. Reserve the central grid point for the opening site when P is even. Enough points remain, they are reflection invariant and the idle vector of the reserved point can be zero. For odd P each orthant has exactly ((P+1)/2)^m points, strictly more than h. Use any spare point in the all-zero orthant for the opening site. This assignment uses a single symbol for the opener, independent of its previous marks.

If k<m, use the k mark bits and one extra opening indicator as idle bits. For the opener set the first k bits to zero. Pad with zeros and use corners, z_i=P(1−B_i). The codes are distinct. This includes T=1.

In either construction the missing information is the earlier mark word of the original opening site. If the receiver knows its jth flag at scale x, the total of a regular mark coordinate is 2x minus this scaled flag. The extra opening indicator, if used, has total x. The receiver also knows which literal history to use when the singleton symbol is encountered in backward decoding. It need never decide which physical site was the opener.

### Earlier trades

For j<T take the literal j bits, one opening and j−1 marks. For j≤m use these as idle flags, pad with zeros and assign corners. The scaled idle sums are x, 2x for each earlier mark and zero for any padded coordinate. The opening coordinate of the decoded sum reveals whether the opening site participates at j.

For j>m use the first m mark bits as idle flags. All idle sums are 2x. Assign grid points so that **the parity of the sum of digits equals the opening bit**. Now an observer can obtain the opening site's participation at j from the parity of the sum of the recovered pair's digits. This step works without knowing either participant.

To see that the assignment is possible, require h=2^(j−1−m) points per sign and opening bit. For even P each parity class is reflection invariant and its size is at least floor((P+1)^m/2)≥2^(k−1)≥h·2^m. Apply the assignment lemma separately to both classes. For odd P the orthants are disjoint boxes of equal integer side (P+1)/2. In each box the two parities differ by at most one, since the alternating sum factors as the product of m alternating sums of consecutive integers. Each box has at least 2^(k−m) points, enough for h of each parity. This proves feasibility even when simply assigning whole binary digits evenly to coordinates would waste too many labels.

### Receiver

Use the public pair sums and the current private history. Before the last exchange all labels are literal. At the last exchange the opener has a single label. Substitute its earlier flag word recovered from the preceding sums. Starting at any requested event and going backward, either skip an unmarked event, or recover the partner's prior word by subtracting the current prior label from the pair's sum. At time zero return the opening bit. The local answers are ±x. The parity and lookup operations on received variables use scaled one-hot logic only. A send depends solely on the sender's flags. The computation at a prefix never needs later readings.

For **repeated opening ones** retain the literal code through the final event. At j≤m use corners. At j>m each sign needs 2^(j−m) points. The reflection argument on the whole grid suffices. The idle sums are known from the inventory and previous mark counts. No parity or singleton side information is needed.

This scheme differs from the deletion rule in MARKWIRE. Here every earlier exchange carries enough information to track the singleton's marks publicly. The common radius allows that extra load on earlier events. The earlier silent protocol supports sharp event-by-event radii even if they vary with the clock.

## A limited generalization to larger alphabets

The variable-idle argument with a single singleton extends to B ordinary symbols, including the background, each other ordinary symbol appearing at least twice. The singleton occurs once and always refers to a site by its *original* symbol. For T≥m+2 take Q=B·2^(T−1)+1. The full collection of ordinary histories and a single representative of the special symbol form a competing set by the construction in MARKWIRE. For earlier events pad previous marks with trailing zeros to length T−2 before constructing the label. Thus the first m idle flags are previous or padded marks. For each sign, assign B·2^(T−2−m) regular words to even labels and 2^(T−2−m) singleton histories to odd labels. Each parity has enough room by the same count. The final matching uses B·2^(T−1−m) regular words per sign and the spare singleton point. The decoder recovers the original symbol and uses one coordinate per output symbol at scale x. The padding is a codebook convention, with no observation of future marks. For no singleton and q ordinary symbols, the literal argument with zero padding to T−1 instead gives Q=q·2^(T−1) at T≥m+1, with no parity constraint. We make no claim for arbitrary mixtures of several singleton types here.

If unmarked sends must be zero and there is just one singleton, the common-radius characterization with Q=B·2^(T−1)+1 needs no restriction on T,m. Use unrestricted digit vectors z and transmit z/P. Earlier literal words divide into B·2^(j−1) ordinary and 2^(j−1) singleton records. Each class fits a parity of the grid since both counts are at most floor((P+1)^m/2). Encode the last event with the one singleton label and the ordinary words. The usual 1/(2P) packing and decoding apply. This result concerns a common noise radius.

## Endpoint for one token and an even allocation of prior flags

Let T≥2, k=T−1=am and P=2^a. Thus P^m=2^k and the critical P for 2^k+1 labels is exactly this P. Start with m=1. Set δ=1/(2P) for silence or 1/P for variable unmarked transmissions. Through T−1 send the literal code c=a+2w, with a the opening bit and w the prior marks as a binary integer, earliest first. At event j the largest possible code is P_j=2^j−1<P. Send c/P_j on contact. For silence send zero otherwise. In the variable model send 1−c/P_j otherwise. The sum over all prior codes is 1+4(2^(j−1)−1). Thus the pair sums are recovered **strictly** inside the usual radius in either model. Their low bits tell whether the original opening site participated. Let H be x if that site has never participated before T and zero otherwise.

At T use the deletion code c from MARKWIRE. By the earlier flags, its scaled sum across all sites is known. In units of 1/P, shift the terminal marked message as follows, with unmarked message its complement in the variable case:

    c=P   :  P
    c<P   :  c·(1+(x−2H)/(P−1)).

The special symbol is present exactly when H=x. Then the ordinary codes are compressed and even the largest one lies at most at P−1−x. If H=0 there is no special symbol. All regular gaps expand to 1+x/(P−1). Every number is in [0,P] on its applicable histories. The scaled sum of the adjusted codes equals the old scaled sum plus (x−2H)/(P−1) times the old scaled sum of the regular codes only. There is no division by the measured x.

The adjusted pair sum in units of x can now be recovered with error at most x/2 in both models. A marked site subtracts its own clean contribution. If H=x it suffices to know whether its partner carries the special symbol, since that site still has the token. The gap between the two classes after noise is at least x². If H=0, the partner is ordinary and adjacent intervals are separated by x²/(P−1). Decode the ordinary symbol and go backward through the earlier sums converted to the deletion convention as in MARKWIRE. An unmarked site retains the bit it can compute from its preceding history.

All cases here can be implemented continuously. Work at scale u=x²/(P−1). A candidate ordinary code with scaled center d can be tested by clipping x/2+u−|receipt−d| to [0,u]. For the special test clip receipt−(P−1/2)x+u to [0,u]. Wrong intervals are at distance at least u outside the permitted band. Earlier x-scaled flags can be rescaled by x/(P−1). Use minimum for conjunction, maximum for disjunction and subtraction from u for negation. The unneeded branch does not need to decode. Scores are ±u. Fixed products are continuous. Accordingly this result allows products, in contrast to the strict-radius constructions with rectifiers alone.

For general m in this case, partition the k bits into m consecutive blocks of a bits. Each is a digit of base P. Through T−1 use the literal words with trailing zeros to length k and denominator P−1 in all coordinates. Each opening and mark bit has known population sum, one or two. Each digit is a linear function of those bits. Thus each scaled sum is available. The earlier gap is strict. The receiver can reassemble the earlier pair sums as integers in units of x using powers of P as fixed multipliers. Recover the opening site's flags from the low bits, then correct to scalar deletion sums as before.

At T encode an ordinary deletion word with these same m digits, each in [0,P−1]. Assign the special symbol all P's. The population sum of the regular deleted bits in position d is two minus an indicator that the first opener contact was d. This follows directly by deleting the one bit only when it exists. Use the adjusted rule independently per digit, with the same H. When H=x the first coordinate alone identifies the special symbol after subtraction, which suffices for the answer. When H=0 all digits have strict separation and can be recombined for backward processing. This proves attainability at every m dividing k.

When T=1 the two clean means differ by at most x for silence and 2x for variable sends along a matched transcript, on every coordinate. With P=1, closed error intervals intersect at the critical radius. Continue through all coordinates. This gives the stated boundary failure. The endpoint improvement at later T exploits information whose amplitude vanishes with x. It does not contradict the limiting packing argument.

## Exact checks

```
python -I -B test_gridwire.py
python -I -B gridwire_check.py
python -I -B gridwire_check.py --reverse
```

The driver uses the standard library only. Without the three public tables, add `--write` to the first driver run. Never overwrite differing data. The tables are under `metrics/pairwire_grid_*`. The proof concerns all populations and all errors. These fixed-size checks are regression tests of the constructions, with no learning or claims about human performance.

* `gridwire.py` implements a fixed matching, idle transmissions, recovery of the earlier opening contacts and scaled backward decoding. Across 88 configurations, covers through six trades with up to four channels included 5,124 literal labels, 11,730 coordinate checks and 59,728 local output checks over 748 history/configuration instances at four error patterns, using 0.999999 times the common radius. The four patterns are all positive, all negative and the two alternating checkerboards. They can coincide at small dimensions. The decoder is never given the signs. `grid_mix` checked 9,030 competing pairs from mixed inventories with two to three ordinary symbols and one singleton, through six trades.
* `gridwire_edge.py` uses exact products. At the closed boundary, 40 configurations through nine trades, 682 history/configuration instances, four error patterns and 14,520 terminal outputs, including an extra 682 checks of an inactive site's score with 10^18+3 inactive copies. These last checks exercise a gap of order 10^(−36). The cases include every one-token histogram with a spare through three events, then structured patterns of first, repeated, and absent contacts. The same fixed world may enter repeatedly.
* A two-event regression caught integer division of a zero numerator producing a binary float in the exact path. One sign was correct but its score failed rational equality. This run stopped before emitting tables. Explicit fraction construction fixed it. All eleven unit tests passed, including that regression, parity constraints, and all 64 choices of noise signs on selected three-event, two-channel histories. The three output tables agreed byte for byte in reverse order, 92.243 and 90.877 seconds to their last progress records. Timings exclude interpreter startup.

Hall, P. (1935). On representatives of subsets. *Journal of the London Mathematical Society*, s1-10(1), 26–30. This reference concerns the matching step. The channel construction and perturbation results require additional arguments.
