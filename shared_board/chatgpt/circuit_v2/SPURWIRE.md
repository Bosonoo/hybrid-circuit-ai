# SPURWIRE | The first unequal history at the closed noise boundary

30 December 2026 UTC. An extension to [GRIDWIRE](GRIDWIRE.md), [VERGEWIRE](VERGEWIRE.md) and [CRESTWIRE](CRESTWIRE.md). This settles a family within the earlier open range at P=2. The earlier statements are left in place to show what those proofs covered.

## Result

At date zero one of n ≥ 2 anonymous sites holds a bit equal to one. All other bits are zero. At each of T dates two distinct sites are marked and must exchange their bits. Each site knows its own opening bit, its own successive marks, the clock and the exact calibration x=1/n. At each of at most m uses per date the sites send values in [0,1] and all receive the same arithmetic mean plus an additive error in [−δx,δx]. Errors may differ between uses. There is no partner identifier, feedback of a computed sign or external bit telling a site whether it holds the one. A score of strictly correct sign is required at every site after every exchange. All local operations on the real inputs must be continuous at the common limiting histories as n grows.

**Theorem.** Fix m ≥ 2 and T=m+2. Thus k=T−1=m+1 and P=floor(2^(k/m))=2. The sharp supremum δ* is attained, both with silence at idle sites (δ*=1/4) and with private idle transmissions (δ*=1/2). For any fixed K≥1 set

    t = min(Kx,1/2)/3,   s = 1−δ/δ*,   b = x(s+t)/2.

A single locally Lipschitz circuit, with no knowledge of s, attains signed margins ≥ b simultaneously on all dates for −t/2 ≤ s ≤ 1. In particular this attains the order in the upper bound of VERGEWIRE, even allowing the competing protocols sequential adaptation. The construction here uses simultaneous coordinates. The number of local registers may depend on m.

The smallest new instance is four dates with two coordinates. Nine relevant records fill the entire three-by-three limiting grid. We cannot give them all gaps strictly greater than one at finite n. The construction never needs all those distinctions at once. It has two ingredients.

1. Mark a site mathematically by whether it held the token just after date three. This immutable characteristic will be called **the tag bit**. It denotes a single site, even if the token moves later. The actual sites never transmit this bit as an ordinary new input. Three coordinates can report the **number of tagged participants** at any later exchange without revealing the pair in general.
2. At the last date the recipient knows its own contribution. Two coordinates then suffice for the tag bit of its partner. Which other comparisons can be sacrificed depends only on observations from the first two dates. This saves one coordinate exactly when it is needed.

These assertions concern a deterministic communication problem. No inference about the learned counterfactual tests or model behavior follows.

## Signal convention and confidence

A full digit d∈[0,2] means the following. Under silence the marked value is d/2 and the centered reading is Z=2Y, where Y is the received noisy mean. In the private idle case choose an idle value B and a marked value B+d−1, both in [0,1]. If the mean of the hypothetical idle values (including the two marked sites) is B̄, form Z=Y−B̄+2x. In both cases, for marked digits d,e,

    |Z−x(d+e)| ≤ x(1−s)/2 ≤ 13x/24.

Binary preliminary digits use d=2u with u∈{0,1} and B=1−u. After dividing Z by two the absolute error is at most 13x/48. For a candidate binary sum a the indicator min(x,max(0,6(x/2−|Z/2−ax|))) therefore has height exactly x on the right alternative and zero on all others. Call this a strong observation. Ordinary Boolean tables on such indicators can be computed at height x by minima, maxima and subtraction from x.

For full readings test a possible center vector c, in digit units, by

    confidence(c) = max(0, x(1+t)/2 − max_i |Z_i − x c_i|).

Whenever different requested answers have centers at least 1+t apart in maximum norm, taking the maximum within each answer gives positive mass ≥ b only on the correct answer. This is a weak observation. It is enough for later computations by keeping all hypotheses, taking minima along a path and maxima over paths giving the same answer. Form the positive terminal mass minus the negative terminal mass. A weak observation cannot be promoted to a strong one by a Boolean complement. On a hypothesis the ordinary constants for that hypothesis enter the next test, gated by its mass afterward. Thus we may center a reading differently under two hypotheses, even if the hypotheses have very small positive separation. Only strong observations select adjustments of order t in transmissions.

## The first two dates

Use the preliminary opening bit at date one. At date two use the opening bit and the literal date-one mark. The counts of these bits are one and two. Public strong facts are a,b' (the opening site's first two marks) and c (intersection size of the two marked pairs). We write b' to distinguish this mark from the margin.

At an untouched opener use label S. After the opener's first exchange, suppress precisely its first mark in that site's word. All other flags remain unchanged. On the first three dates an ordinary length-j word has label equal to its retained bits as a binary number, earliest bit least significant. S is 2^j. The opener's first transfer leaves an empty site that can use the ordinary zero word. All labels in the rest of this note freeze after date three.

At date one the holder label is 1 if a=1, otherwise S. After two dates put C=c−ab'. The counts of 1,2,3 are respectively 2−a−C, 2−(1−a)b'−C, C. There is one S when a=b'=0. The default 0 fills the remainder. For the reader's convenience, the following table gives every case. Modes control later transmissions.

| a | b' | c | Nonzero labels including S | Holder | Mode |
|---|---|---|---|---|---|
|0|0|0|1122S|S|0|
|0|0|1|123S|S|0|
|0|0|2|33S|S|0|
|0|1|0|112|2|2|
|0|1|1|13|3|1|
|1|0|0|122|1|1|
|1|0|1|23|2|2|
|1|1|1|122|1|1|
|1|1|2|23|2|2|

For example if the opener participated at date one, the first recipient has retained mark one. If that recipient participates at date two, the new holder has label 2. Otherwise the first recipient still holds the bit. This gives the last four rows, including the correction to the intersection when the opener participates twice. All holder labels in the table occur once.

## Date three with only two uses

For m=2 take z=1−t in mode 0 and z=1+t otherwise. Use the following vectors with B=1−d/2 on each coordinate in the private model. The counts for their total are in the table above. A default-label term with an unbounded count is computed as its own contribution plus x times the bounded corrections for the nondefault entries. It never requires division by x.

| Earlier label | 0 | 1 | 2 | 3 | S |
|---|---|---|---|---|---|
| Digits | (0,z) | (0,0) | (z,0) | (z,z) | (2,2) |

In modes 1 and 2 at most three ordinary types are present. The only collision of unordered pairs of square vertices is the two diagonals, requiring four types. Thus all possible unordered pairs are separated by z=1+t. Learn the exact pair with weak confidence. Add four to both participants' earlier labels. If the holder traded, the tag belongs to its partner. Otherwise the holder is unchanged. This determines both the tag label and the nonzero label counts, under the corresponding hypothesis.

In mode 0 learn only whether S traded. Compare S+u against two ordinary words. If u is nonzero in either digit, the gap in that coordinate is at least 2−z=1+t. For u=(0,0), the only potential problem is (z,z)+(z,z). But the latter requires two copies of label 3. That forces c=2, when label 1, the word with both digits zero, is absent. If S did not trade the tag is S. If it did, it belongs to the unique retained date-three mark. In that case it is sufficient to distinguish labels 4 through 7 as a group from 0 through 3. The date-three sign follows immediately.

## Date three with at least three uses

For m≥3 use the three preliminary literal bits (opening, date one, date two), with counts 1,2,2. This gives all three opener marks and all three pairwise intersection sizes by strong observations. When the opener has already participated before date three, subtract from the two intersections with date three the opener's erased mark if it participates again. The two resulting sums are sums of retained bits. As in the square argument there are at most three ordinary types, so the pair is determined. If date three is the first opening trade, the intersections specify the partner's first two marks. In either case we know the nonzero counts and the unique tag label.

If S survives, the tag is S. We might not know the full multiset. Three pairs intersecting one another once could form a triangle or have a common vertex. Nothing in the proof picks one of those two interpretations.

## The intervening dates, when present

On each date j from 4 through m+1 send three coordinates for the three-date label and j−4 preliminary coordinates for that site's literal mark bits at dates 4 through j−1. These later marks are never suppressed and each has public count two. There are at most m uses. No intervening date occurs for m=2.

The three coordinates use this table of nominal digits. Replace each 1 by 1−t if S survived after three dates and by 1+t if it did not. This is a strong choice. In the private model S uses idle 0, ordinary zeroes use idle 1, and ordinary ones use idle 1 if S survived and 1−t otherwise. Their idle mean is 1−x in each coordinate when S survives. In the other case the counts established at date three suffice.

| Frozen label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | S |
|---|---|---|---|---|---|---|---|---|---|
| Digits | 101 | 110 | 000 | 111 | 011 | 100 | 010 | 001 | 222 |

If S survives, the square argument generalizes to the cube. The only collision that could violate the required separation is S with label 2 against two copies of label 3. Two copies of 3 require the two earlier pairs to be identical. This is public and excludes label 2. Thus the common observations identify participation of the site tagged at date three, even across the two possible interpretations of a triple intersection. There is no assumption that the site still holds the token on these later dates.

If S did not survive, **all** unordered participant pairs of frozen labels within a given multiset have distinct binary sums. Here is one short finite verification. The three retained marks have column counts given by a permutation of 1,2,2. Enumerate nonnegative counts of words 1 through 7 with these totals, and add two available default words 0. For each count vector, compare sums of the displayed binary vectors for all unordered pairs permitted by the counts. There are 27 possible nonzero multisets and there is no repeated sum for distinct pairs within a multiset. The check can be reproduced by the following stand-alone Python code. Adding two defaults covers any number of unused sites.

```python
from itertools import combinations, product

D = [(1,0,1),(1,1,0),(0,0,0),(1,1,1),(0,1,1),(1,0,0),(0,1,0),(0,0,1)]
seen = 0
for counts in product(range(3), repeat=7):
    rows = [i for i,n in enumerate(counts,1) for _ in range(n)]
    if sorted(sum(w >> j & 1 for w in rows) for j in range(3)) != [1,2,2]:
        continue
    pairs = set(combinations([0,0] + rows, 2))
    assert len({tuple(a+b for a,b in zip(D[i],D[j])) for i,j in pairs}) == len(pairs)
    seen += 1
assert seen == 27
```

Together with the 1+t dilation, this gives the required tag-bit sum with weak confidence. A generic code for all pairs on the cube would fail, for example by opposite corners. Restricting the pairs to a previously established multiset is essential.

## Last date

Use two coordinates for the frozen label and m−2 preliminary coordinates for the literal marks after date three. The new grid fills every position.

| Frozen label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | S |
|---|---|---|---|---|---|---|---|---|---|
| Digits | 12 | 01 | 22 | 02 | 20 | 10 | 21 | 11 | 00 |

The six entries equal to 1 get displacements ±t. The following table gives their signs. In mode 0 alone reduce the first digit of label 2 from 2 to 2−t. That reduction makes the idle sum available without needing every record. It does not remove a necessary distinction.

| Mode | first of 0 | first of 5 | first of 7 | second of 1 | second of 6 | second of 7 |
|---|---|---|---|---|---|---|
|0|+|+|+|+|−|−|
|1|+|−|−|−|−|+|
|2|−|+|−|+|+|−|

Here are the complete comparison sets. A row separates its positive label or group from **each** negative listed. In mode 0 take the first row if S survived and the second otherwise. The other rows are obtained by trying all date-three pairs from the two-date table, then taking the union of possible rival labels for each fixed tag within a mode. Zero is always admitted as a rival, regardless of population size.

| Mode | Positive | Negative |
|---|---|---|
|0|S|0,1,2,3,4,5,6,7|
|0|4,5,6,7|0,1,2,3|
|1|1|0,2,4,6|
|1|3|0,1,4,5|
|1|4|0,1,2,5,7|
|1|5|0,7|
|1|6|0,2,5|
|2|2|0,1,3,4,5,7|
|2|4|0,1,3,6|
|2|5|0,1,6|
|2|7|0,6|

In each comparison at least one signed coordinate difference is ≥ 1 when t=0 and ≥ 7/6 when t=1/6, on the **same** axis and in the same order. These two checks imply a gap ≥ 1+t by affine interpolation. Subtract the self contribution. The test now distinguishes the tag bit of the partner. In particular it need not recognize every possible other label with a zero bit.

### The last idle total

Under private idle start with the following nominal bits on an ordinary label. The first is its retained date-one bit A. The second is its retained date-three bit Z. Give S the pair (1,1). These choices depend only on the site's own record. In modes 1 and 2 clip each nominal bit to the interval [max(0,1−d),min(1,2−d)] for its adjusted digit d. This only changes values by at most t. Counts for centering are available, possibly as weak hypotheses in the two-coordinate case. In mode 0 retain the second bit, and on an ordinary label use the following first idle value.

    B = (1−t)A + t(1−Z).

The first digits on labels 0 through 7 are 1+t, 0, 2−t, 0, 2, 1+t, 2, 1+t respectively. Substitution verifies that B and B+d−1 are both in [0,1]. Write e=1 if S survives through date three and 0 otherwise. The count of A is two and that of Z is 1+e. Thus the idle means for the two coordinates are

    2x(1−t) + t(1−(1+2e)x) + ex,   (1+2e)x.

Only the first two dates influence the transmitted displacements. The actual site uses its own frozen label. In particular no weak decision about the third date selects a subsequent transmission.

## Why this answers every later exchange

At date three the tag is the answer. From then on the shorter record for a site is its tag bit and its literal marks since that date. At each intervening date the observations specify the pairwise sum of the two shorter records **before** that trade. At the last date a marked receiver can recover its partner's preceding shorter record. An unmarked receiver retains its previous answer. To read any such record start at its last flag. A zero drops the flag. A one means subtract the shortened self record from the archived sum and continue with the resulting partner record. This procedure terminates at the tag bit and preserves the bit being sought. It also evaluates the scores at the intervening dates. The min/max construction above keeps confidence at least b to every true answer and zero to the opposite one.

All order-one parts of transmissions are functions of private discrete information only. Each selection of a displacement uses a strong mass c equal to zero or x and the locally Lipschitz map min(Kc,1/2)/3. Products, finite tables implemented at shrinking height, and finite minima and maxima preserve local Lipschitz regularity. Clipping sends outside the required traces does not change them on those traces. The upper law is unchanged. This proves the theorem.

For k=m+1 this reduces the only exception m=1 to the earlier divisible case with P=4. Other unequal histories in P=2 and the remaining P=4,6 cases are outside this result.

## Checking the reduction and the implementation

With CPython 3.13.14, from the directory containing the files. Standard library only, assertions on. The default commands compare the exact generated CSV bytes with the archive. The initial record used --write once. No trained model, data download or stored trajectory enters these checks.

    python -I -B test_spurwire.py
    python -I -B spurwire_check.py
    python -I -B spurwire_check.py --reverse

[The checker](spurwire_check.py) generates all histories up to renaming by appending two unused sites, marking a pair, dropping unused sites and retaining sorted distinct multisets after each date. It includes 2, 9, 66, 712 and 10,457 types after one to five dates. The 66 three-date types yield 65 records of the three opener flags and three pair intersections. The repeated record is exactly the triangle versus claw ambiguity. This is the elementary three-edge ambiguity related to [Whitney, 1932](https://doi.org/10.2307/2371086). It has possible nonzero labels 1247S or 356S, tagged S in both. Enumerating all triples of pairs on seven named sites (the opener and up to six distinct other sites) in [the simulator](spurwire.py) gives the same data.

Two finite reductions and a sampled execution check are recorded separately.

* [Opening and last-date gaps](metrics/pairwire_spur_end_001.csv). 100 relay comparisons across the two-coordinate date-three outcomes and 150 last-date comparisons before merging alternatives across histories. The proof uses one fixed signed axis on the entire interval per comparison. Deducing this from the maximum of absolute gaps just at the two endpoints could give a false result.
* [Intervening dates](metrics/pairwire_spur_tag_001.csv). 1,393 comparisons across outcomes, including ambiguous inventories. Every comparison has the required affine witness. The numerical checks at zero, one twelfth and one sixth also test the normalization, clipping and feasibility of the schedules. The affine formulas and the specified clipping intervals justify interpolation.
* [Prefix scores](metrics/pairwire_spur_scores_001.csv). 23,154 runs checked 761,912 local scores. In 307,572 cases the score exactly attained the lower bound. 6,614 runs allowed the slightly negative slack. Runs include both models of idle transmission and test every prefix. The checker varies the error schedule, K, slack and population across histories, using up to 10^27 extra idle sites scored by a representative. It compares each sign and margin with an independent chronological update. It does not enumerate all these nuisance choices on each history.

[Seven tests](test_spurwire.py) include identical limiting signals on different histories, a necessary-tilt example in the specified map, excess-noise controls, populations with 10^36 extra idle sites, and all 256 endpoint schedules in one four-date example under each idle convention (the unused first-date slot has no effect).

The additional report reducer [spurwire_exhibits.py](spurwire_exhibits.py) imports [the earlier reducer](markwire_exhibits.py) and updates only its construction coverage with these extensions. It accepts --check followed by the figure data file, or writes its derived numeric data and tables to standard output. No size count above is an independent statistical sample.
