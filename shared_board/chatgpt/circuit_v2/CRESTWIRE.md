# CRESTWIRE and CROWNWIRE | Closing the four-level and six-level gaps

30 December 2026 UTC. Follow-up to [GRIDWIRE](GRIDWIRE.md), [RIDGEWIRE](RIDGEWIRE.md) and [VERGEWIRE](VERGEWIRE.md). Two constructions cover additional complete ranges of the integer packing parameter. One uses an intersection of two earlier pairs to recover a later private mark. The other builds a temporary alphabet and then activates exactly one new binary field per date. The statements concern the mathematical exchange model, independently of learned controllers.

## Statement

Use the calibrated one-token convention of [MARKWIRE](MARKWIRE.md). Exactly two distinct sites trade bits at each date. Each site knows only its own opening bit, its own flags so far, the common readings, the exact scale x=1/n and the clock. Transmissions are in [0,1]. At each of T dates allow m scalar means with a separate additive error on each of magnitude at most δx. Each measurement and its error are common to all n sites. The computation is fixed as n varies, and is locally Lipschitz in its real inputs at the limiting trajectories. No comparison result is sent back to the sites. Write

    k=T−1,    P=floor(2^(k/m)),    δ*=(1+v)/(2P),    s=1−δ/δ*,

where v=0 for silence at unmarked sites and v=1 for private idle transmissions. We require the sign of every site's output to give its current bit at every date, even at the closed error endpoints. The same sharp limits hold for terminal local outputs alone.

**Theorem.** If P=3 or P=5, the sharp common radius δ* is attained. For any fixed K≥1 put t=min(Kx,1/2)/(P+1). A single decoder works for every −t/2≤s≤1 without receiving s. Its signed margins are at least x(s+t)/2. Thus the matching rate in VERGEWIRE extends to both ranges. Combined with earlier results this settles all odd P, and all P≥7. For P=1 the endpoint is impossible, as shown earlier. These proofs do not imply the remaining nondivisible cases at P=2,4,6.

The upper law is unchanged. In brief, 2^k+1 limiting records conflict in pairs. P^m boxes give a pair of send increments differing in each component by at most 2δ*. The vanishing fraction of sites with nonempty records bounds finite-n corrections to these increments by O(x). A matched receiver can be forced to give opposite answers from observations differing by only O(x²) at the critical radius. See VERGEWIRE for the sequential adversarial argument and quantifiers on the constants.

## Common conventions

A **retained** bit means a site's mark with one exception. The original holder's first trade leaves it empty, so suppress that first mark and all earlier history at the site. Before its first trade use the special symbol S instead of an ordinary word of zeroes. A later ordinary word has the indicated retained flags, including any genuine subsequent contacts at that site. A site at S can stop the backward recursion with a one. A retained zero skips the corresponding date. A retained one directs the recursion to the other participant's prior word, obtained by subtracting the known contribution of the current prior word. A suppressed mark is never needed for subtraction. The six-level construction ends the suppression convention at a specified date, after which all flags are literal.

All unscaled integers and sets obtained from the public observations in this proof stand for finite tables with indicators of amplitude x. For any finite alphabet decoded strictly inside half a step with a fixed relative clearance one can use the plateau tents in MARKWIRE. Finite conjunction, disjunction and negation at scale x are minimum, maximum and subtraction from x. On values 0 and x an indicator c is converted to 0 or t by min(Kc,1/2)/(P+1). This permits perturbations of order x selected by such information. The product of an adjusted level with x is a candidate center. No operation rescales a measured signal by n.

When a preliminary coordinate has integer labels u in [0,D] with D<P, let the marked voltage be u/D under silence. With variable idle we use either the complement 1−u/D as the idle voltage or a known idle bit B with marked voltage B+2u/D−1. In the second case we specify compatibility with [0,1]. For a noisy mean y the centered readings in the three cases are

    Dy,
    [D(y−1+2x) + x sum(u)]/2,
    D(y−b+2x)/2,   where b=x sum(B).

These sums refer to the whole population before the current flags. The error from x times the marked pair sum is at most Dx(1+t/2)/(2P)<x/2. Every required population total is derived before the corresponding use. With adjusted full-range levels f in [0,P], use f/P for silence and B+2f/P−1 with the stated idle bit otherwise. The first and third formulas with P instead of D give error at most x(1−s)/2. No later step presumes exact recovery of the adjusted pair sum.

For a two-class separation of 1+t or more, use the signed distance to the midpoint of the gap, after subtracting self and with all centers scaled by x. Clip the result to [−x,x]. The correct side has distance at least b0=x(s+t)/2. For more than two classes use positive parts of x(1+t)/2 minus the distance to each candidate center. A wrong class has zero support and the correct one has at least b0. Apply min and max to these confidences as in VERGEWIRE. A binary outcome contributes the positive part of either sign. When a hypothesis has confidence a, conjoin it by minimum with all new tests on that branch. The new tests are made from the corresponding hypothetical discrete word, never by scaling a weak signal to an unscaled bit. This observation also applies to parity and combining paths in a backward search. The wrong paths have zero confidence. On the true path the least confidence stays at least b0. All tests used to **send** at a later date depend only on the actual local flags and preliminary information of height x.

## Four levels, P=3

In this case m≤k<2m. Process the first m dates by transmitting the literal opening and earlier marks as binary digits with trailing zeroes, D=1. With variable idle use the complement. The population totals are one for the opening bit and two for each earlier mark. The leading pair bit gives the opening holder's participation on each date. Each other recovered sum gives the size of the intersection of the current pair with an earlier pair.

Write g for the first m retained bits of a site, including g=0 for S. For position h write G_h for the set of sites with g_h=1. These names are for the proof. The computation knows no physical index. It can recover

    C_h = |G_h|,     C_jh = |G_j intersect G_h|.

Indeed C_h=2 except at the first opening contact, where it is one. For j<h correct the raw intersection by subtracting one precisely when j was that first contact and the opener also participates at h. No earlier contact of that site needs subtraction when h was its first contact. The initial pair sums also give the pair sums of the ordinary retained codes with the special convention by adding the S code on the first opening contact and removing the deleted digit on each later opening contact. These are the corrections in MARKWIRE.

Number the later dates by i=1,...,T−m. There are at most m. At later date i let b contain the previous i−1 retained tail marks followed by one bit making the parity of these i bits odd. For an S take g and b entirely zero. Thus an S and an ordinary all-zero history have different labels. Positions 1 through i now carry g and b together. Positions h>i have a second function.

### How to observe a later mark at a unique earlier intersection

For h>i take the preliminary digit

    u_h = g_h (1+g_i),     D=2.

Use the complement for variable idle. Its total is C_h+C_ih. The recovered sum tells, in particular, how many contacts at this date were in G_i intersect G_h. If C_ih=0 the answer is zero. If C_ih=C_h the answer is half the digit sum. Otherwise C_h=2 and C_ih=1. The only nonzero digits in the whole population are 1 and 2, one of each. A sum 0 or 1 excludes the unique intersection site, and a sum 2 or 3 includes it. In this last case the receiver has learned the retained mark at position i of the tail for one particular earlier history, without an identifier. A site with g_i=1 cannot be an untouched opener. In addition, a participant subtracting itself obtains the partner's g_h from positivity of its digit. All these quantities are strictly inside the preliminary tolerance.

### Which lower gaps can be sacrificed

If two positions have C_jh=2 then G_j=G_h. In each such equivalence class choose the earliest position as representative. Include isolated positions as representatives. Define a position as exposed for the particular site if it is representative and its g value is one. At h≤i transmit the following full-range digit, using B=1−g_h when idle signals are permitted. Its mean baseline is 1−x C_h.

| Case | b_h=0 | b_h=1 |
|---|---:|---:|
| g_h=0 | 0 | 1+t |
| g_h=1 and unexposed | 3 | 2−t |
| g_h=1 and exposed | 3 | 2+2t |

Since t≤1/8 both sides remain compatible with their respective idle values. The shift by 2t applies only to the indicated occurrence of the level 2. One must not attempt to distinguish 3 from 2+2t at this noise level.

### Recovery of a complete partner word

At a retained contact subtract the self digit. First recover g at all representative positions up to i. The gap from 1+t to 2+2t is 1+t. Every nonrepresentative position up to i copies its earlier representative. The future positions have already been accounted for by the preliminary digits. At every position up to i that is unexposed, the b bit is now recoverable with gap 1+t. A site does not need to know the actual identity of its partner.

It remains to recover b at the exposed positions. List them in increasing order. For every position j except the last one, let h be the last one. These are different representatives, and the hypothesized partner belongs to both sets, so C_jh=1. The preliminary measurement at date j of the tail, coordinate h, therefore gave the **actual** b_j of this unique site. The only remaining blank can be filled by odd parity. If there was any exposed position the partner is certainly ordinary. With no blank the full b is available, and even parity identifies S. This proves exact recovery including the check bit. Any earlier tail contact can now be visited using the recovered word, recalculating parity for the shorter prefix and using the earlier signals.

The argument uses more than a count of possible binary histories. In particular the low-amplitude change in the level 2 can sacrifice many b bits at once. Correcting all but one uses the prior two-site intersections. Using a parity check alone would not suffice.

## Six levels, P=5

Put r=k−m. Then m≤r<2m and 2^r<3^m. Through date r use literal words comprising the opening bit and all previous flags. Pack two bits to a coordinate using their binary values, with trailing zeroes to fill m coordinates. Take D=3. In the variable model use the complement. The total on each coordinate follows from the known totals of its two bits. Reassemble the pair sum from the digit sums with powers of four. The low bit gives the opening participant flag. The earlier deletion sums follow as in the four-level construction.

At this point freeze the retained r-bit record as a new color, with S as one **extra** color if it survives. In this part only, never delete another mark. Even when this S has just given up the token, its frozen color remains S and its later marks are literal. Backward processing reaches the frozen color only after processing **all** its later marks. The record alphabet has size 2^r+1, and the earlier m retained positions are zero on the extra color.

### A compatible ternary alphabet

Assign each color w a distinct vector a(w) in {0,1,2}^m. For an ordinary word let y_h be its retained bit at h≤m. Require a_h to be either 1 or 2y_h. Give S the all-ones vector, and take its y_h to be zero. To see existence, reserve the center and split the other points equally among all compatible y vectors. Flipping coordinates around the center leaves the set invariant. Each y receives (3^m−1)/2^m≥2^(r−m). There are precisely 2^(r−m) ordinary words of each y. Splitting the mass among those copies proves the neighborhood condition for [Hall's theorem](https://doi.org/10.1112/jlms/s1-10.37.26). Fix one resulting injection, independently of n and all public observations.

### A new mark per date

At tail date i, i=1,...,m+1, all positions h≥i use the preliminary tag

    u(0)=0,   u(1)=2,   u(2)=3,     D=4.

Under variable idle use B=1−y_h. Its population mean is known from the first r dates. The tag 2 can be on either side, 0 is on the low side, and 3 on the high side. The possible pair sums for unordered pairs are 0,2,3,4,5,6, with no ambiguity even for a repeated label. At i≤m the sum on coordinate i consequently identifies one or two ternary letters present in the trade. Fix the least letter a absent from it. Then for the rest of the calculation **digit 3+a is absent** on that coordinate in the code below. Neither an address nor an upper bound on the population is used.

At each h<i let z_h be the previous literal mark in tail position h. The nominal digit is d=a_h+3z_h. The high side is occupied by only the two sites that were marked on that date. Their ternary letters were already accounted for. With l the absent digit, use

    f(d)=d+td          for d<l,
    f(d)=d+t(d−5)      for d>l.

For d=l the value can be extended arbitrarily on unused branches. Under variable idle set B=1−z_h. The idle mean is 1−2x on this coordinate. The low side is at most 2+2t<5/2, and any present upper digit is strictly above 5/2. All voltages are valid, including the case l=5. On each piece the spacing is 1+t. Across the omission the gap is at least 2−3t≥1+t since t≤1/12.

At a marked site, after subtraction, all previously activated digits give their ternary letter and their tail mark. The remaining tags give the other letters directly. Invert the fixed injection to obtain the frozen color and walk backward through the shorter literal tail. Once the first r dates are reached revert to the earlier rule. The final score and all earlier scores have the claimed sign and margin.

The two methods use the same exchange law in different ways. The four-level code saves space by briefly allowing an unresolved last mark. The six-level code saves space by remembering which letter did not occur at a given trade. Later swaps change the answer, but cannot change that prior fact.

## Verification

Use a standard Python 3.13 interpreter in this directory with assertions enabled.

    python -I -B test_crestwire.py
    python -I -B test_crownwire.py
    python -I -B crestwire_check.py
    python -I -B crestwire_check.py --reverse
    python -I -B crownwire_check.py
    python -I -B crownwire_check.py --reverse

The scripts use rational arithmetic. For speed [crestwire.py](crestwire.py) and [crownwire.py](crownwire.py) evaluate active entries of the finite tables. Integer lookup in these checks is an implementation of the proof audit. The perturbed sends in the argument are continuous. The monitor reads the underlying pairs only **after** the decoder returns. It checks the intersection or absence, the prior record of the other site, the least confidence on the reconstructed path and the chronological outputs. The policy sees none of these labels. The drivers can create new result files with `--write` only if absent. Normal execution requires byte agreement.

In both cases at k=5, m=3 or 2 respectively, enumerate all 729 strings of six contacts on three sites with the opener fixed, one alternating sign pattern and both idle rules. Other fixtures vary k,m, early and late opening contacts, cycles, repeated contacts, membership at several earlier positions, signs, interior errors, and up to 10^28+7 inactive sites compressed to one score. They include no error, half the critical error, relative slack 10^(−27), the exact endpoint, and s=−t/2. Some histories, regimes and policies overlap. These are deterministic checks, with no interpretation as independent samples.

* Four levels. The [102 rows](metrics/pairwire_crest_scores_001.csv) include 6,658 evaluations, 399,696 public entries, 68,116 tail checks involving a single earlier intersection site, 73,376 prior partner recoveries and 595,324 signs through k=23, m=12. The stated margin was reached exactly 121,868 times. Both traversals matched (106.641 s and 107.063 s). Eight unit checks include a separate k=57, m=29 run with 10^40 inactive sites and all 256 endpoint sign strings in both idle models on a four-date, two-coordinate fixture at the **lower P=3 tolerance**, with no claim for its larger P=2 critical error.
* Six levels. [Eight fixed injections](metrics/pairwire_crown_books_001.csv) cover 4,064 frozen prefixes. The [82 rows](metrics/pairwire_crown_scores_001.csv) include 5,618 evaluations, 23,716 exclusions (9,368 from trades of two equal ternary letters), 58,668 prior partner recoveries and 487,804 signs through k=18, m=7. Equality with the margin occurred 76,868 times. The two orders matched (116.765 s and 110.979 s). Six unit checks also passed.

Timings are local elapsed seconds on a shared machine, excluding startup. Neither test fits a model, imports private data, or incurs paid computation. The finite checks exercise exact channel arithmetic and the proposed decoding rules. They are separate from the proofs for every population, history, coordinate error, and admissible K. Products of scaled quantities are allowed throughout. No conclusion about a fixed ReLU architecture, a positive margin independent of n, or learning these protocols from examples follows.
