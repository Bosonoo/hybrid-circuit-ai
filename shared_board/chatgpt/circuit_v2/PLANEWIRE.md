# PLANEWIRE | A scalar boundary that requires one square under silence

30 December 2026 UTC. A regularity question arising from [GRIDWIRE](GRIDWIRE.md) and [VERGEWIRE](VERGEWIRE.md). In this note a piecewise affine computation is continuous with finitely many affine pieces in a neighborhood of each limiting transcript, for fixed local discrete inputs. A finite circuit of affine maps, rectifiers, minima and maxima is an example. The environment, not the local circuit, takes a mean.

## Result

Use the calibrated anonymous exchange in [MARKWIRE](MARKWIRE.md), with one token, exactly one scalar per date, T dates, k=T−1, P=2^k and x=1/n. Errors on each mean are adversarial, in a common closed interval ±δx. Require strict signs at every site. Let δ* be the sharp constant, 1/(2P) under silence of unmarked sites and 1/P with arbitrary private transmissions in [0,1] when idle.

1. At every T≥2, with silent idle sites, a fixed finite piecewise affine circuit **cannot attain** δ*. The obstruction needs only the final local signs. Even allowing arbitrary continuous send functions does not help if the final score, viewed as a function of the opening calibration and public readings for a fixed local word, remains continuous piecewise affine at the limiting history.
2. Giving the same class just the extra scalar x² at calibration **suffices** for every such T. All further local operations can use affine and rectified maps. All strictly smaller fixed constants already work with no square. Thus in this class the minimum number of added scalar squarings for the closed silent boundary is one.
3. With private idle values and all local functions piecewise affine, the corresponding critical radius is unattainable at T=2 but **attainable at T=3**, with a worst-case margin of at least x²/32. The mean can supply the missing curvature conditional on which sites emit what. It is important that the circuit continues to use that same mean channel, without a locally computed product of variable quantities.

At T=1 neither endpoint can be attained by any procedure of the stated type, by direct overlap of two closed intervals. The negative claim under silence uses actual zero idle voltage. The stronger increment-packing result for a common idle baseline does not automatically transfer to this regularity question. The private-idle construction at three dates is not a theorem at arbitrary longer horizons.

## Why an exact ray matters

For any two words in the MARKWIRE competing set there is a common history with one carrying the token and the other empty. Write the set as S (untouched opening site) and P ordinary words, each an initially empty site with an arbitrary string of k earlier flags. Their limiting final **increments**, defined as marked send minus idle send, must have pairwise spacing at least 2δ*. The limiting set is independent of the public history because only finitely many sites are ever marked. Under silence these P+1 numbers therefore fill the grid from 0 to 1, with step 1/P. Under arbitrary idle sends they fill the grid from −1 to 1, with step 2/P.

Fix a prefix on finitely many sites and pad it by increasing the number of untouched empty sites. Choose earlier noises so that every preceding public observation follows a line y0+x y1, with coefficients fixed as n increases. Under silence, at each date take x times the sum of the two limiting marked sends. By continuity the correction to the actual mean is o(x), inside the allowed interval for large n. With private idle transmissions and piecewise affine local maps, proceed inductively. Along the preceding lines each transmission is affine in x for all sufficiently small positive x. The idle contribution of the ordinary untouched sites is their common value times one minus a constant multiple of x. The remaining contributions are x times a fixed sum of affine functions. Drop the quadratic term, using an error of order x² to follow the line. The coefficients for a fixed prefix do not change with the last test pair.

Consider a receiver J and two possible partners with consecutive limiting increments in this prefix. Suppose they require opposite final answers at J. Their last clean readings have expansions

    μ_low = a + b x + o(x),
    μ_high = a + (b+2δ*) x + o(x).

Here a is the limiting mean. With silence it is zero. The receiver and all previous public observations are identical. At a successful radius δ* the closed bands must be disjoint. The two closest endpoints are within o(x) of the nominal dividing line

    r(x)=a+(b+δ*)x.

The opposite scores and local Lipschitz continuity imply that the score on that line is o(x) along x=1/n. Restricted to all these exact lines simultaneously, the piecewise affine score is affine in x near zero on the positive side. It must vanish identically there. Neither admissible band may contain that zero. Hence at every sufficiently large population the shifts of the two clean centers must satisfy the strict inequalities

    μ_low < a + b x,             μ_high > a + (b+2δ*) x.             (1)

Merely shifting the two means apart is insufficient. Each must move to the proper side of its own nominal center. These statements hold for each test, including when J has a different word in a second test with the same prefix.

### The silent contradiction

If S is interior, realize its two neighbors together with S still untouched. At each earlier date mark both prescribed neighbors, one with a spare, or two spares as required. A fresh receiver can trade with either neighbor or with S. For this same receiver the S reading is the higher member of one neighboring test and the lower member of the other. Conditions (1) contradict each other.

If S is the bottom endpoint, take two copies of its neighboring ordinary word B. Use them together on each of their earlier marks, keep S untouched, and use two other sites on the remaining dates. Let one B receive from S or from the other B. Write u_S and u_B for the actual marked values along the common earlier lines. The two copies of B have the same send. The limiting marked values are 0 and 1/P. By (1),

    u_S+u_B < 1/P,               2u_B > 2/P.

This contradicts u_S≥0. At the top endpoint the reversed inequalities contradict u_S≤1. The construction of the prefix is possible even if B has the all-zero string. Both cases use the same decision at every n, and no finite truncation of the population is assumed.

### One square

For the upper construction use the scalar case of VERGEWIRE with K=1 and its exact calibration, so t=x/(P+1). The only variable products needed in centering are fixed multiples of x², possibly selected by public metadata. To see this directly, before the last date the relevant pair sums and first opening participation are recovered at height x. For a given prior discrete record the adjusted final send is a constant plus a fixed multiple of a public indicator of height x. Multiplying that send by x to form a center requires x and either zero or x². Gate the extra input x² by taking its minimum with the appropriate indicator of height x. This is exact since 0<x≤1. The same argument handles the decision cut, x times a constant plus a fixed multiple of x². The remaining logic uses signed distances, clips and scaled lookups. No other product is needed.

More generally the same single extra input implements the results of [CRESTWIRE](CRESTWIRE.md) for both idle rules, the all-channel divisible construction, and [RIDGEWIRE](RIDGEWIRE.md). For fixed K use xt=min(Kx²,x/2)/(P+1). The products in the population totals use x times one of finitely many scaled counts or a perturbation chosen from finitely many multiples of t. Every term involving xt can be gated by an exact preliminary indicator. This sufficiency claim at additional parameters does not assert a matching necessity there.

## When idle transmissions are private

### Two dates

The interior-S contradiction still applies. Assume S at the bottom endpoint, B the neighboring ordinary word, and C the opposite extreme. For T=2 place both B copies, at least one C and the untouched S in the same prefix by trading two initially empty sites and having enough spares. Use (1) with receiver B trading with S or the second B. Then use (1) with receiver C trading with S or B. The first inequality of the first test forces μ_SB strictly below its nominal center. The second inequality of the second test forces μ_CB strictly above its nominal center. The latter center exceeds the former by exactly 2x, because the all-idle term is identical and the increments for S and C are −1 and 1. But the actual difference is x times the difference of the C and S increments, at most 2x. The top endpoint gives the reversed contradiction. This particular proof uses the simultaneous presence of two B and a C. When the corresponding two words have a mark in common, those three cannot occur together.

### Three dates

Take δ*=1/4. Use literal words at the first two dates as scalar integers divided by 1 and 3 respectively. An idle site sends the complement. From the centered means recover the first opening participation a, the second b and the size c of the intersection of the two pairs. In fact the clean integer sums are a and b+2c. Their public values at scale x are within x/8 and 3x/8 after centering. All nine possibilities are indexed exactly by clipped tests of height x. Earlier local signs follow from these values and the site's own flags.

Use the following terminal levels. The retained bits are written in chronological order. The opening holder that has traded suppresses only its own first contact.

| d | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Record | S | 11 | 10 | 00 | 01 |

Put j=c−ab. The counts outside the default level 3 are (1−a)(1−b), j, 2−a−j and 2−(1−a)b−j at levels 0,1,2,4 respectively. Their sum M is positive. The unique positive level H equals zero when S survives. If a=1, H is 4 when j>0 and 2 otherwise. If a=0 and b=1 it is 1 when j>0 and 4 otherwise. These claims follow by following the opener's first trade and asking whether the new site took part in the second one. They are also independently checked from all prefixes with the opener fixed on six sites.

Take A=1/16. Use constants R and D_d from the table below, with unlisted D_d equal to zero.

| Case | R | Nonzero D_d |
|---|---:|---|
| H=0, no level 1 | 0 | none |
| H=0, one at level 1 | −1/2 | D_1=1 |
| H=0, two at level 1 | −3/2 | D_1=D_2=D_3=1 |
| H=1 or H=2 | −1/2 | D_H=−1, D_(H+1)=1 |
| H=4 | 3/2 | D_1=D_2=D_3=−1 |

Set β=−AR/M. For a marked site at level d and an idle site at that level use respectively

    d/4 + x(β 1{d=3} + A D_d),       1−d/4 + xβ 1{d=3}.

Every coefficient is a fixed table constant, including the apparent division by M. Select it by the earlier indicators. The endpoints d=0,4 are unperturbed. At all other levels the absolute change is at most 5Ax/2, within bounds.

If the two marked levels are d,f, write C_d for the count at each level other than 3 and put C_3=0 for the next formula. The true mean equals

    1/4 + x [Z+(d+f)/2−2] + A x² [R+D_d+D_f],
    Z = β + sum_j (3−j) C_j /4.

Indeed exactly n−M sites make the adjustment βx irrespective of the last flags. Their combined mean includes −Mβx². This is the required extra term supplied by the averaging operation.

An inactive site keeps its known sign. A marked holder must give up its token. For a marked nonholder at d subtract 1/4+x[Z+(d+H)/2−2] from the receipt. Use as score the lesser signed distance to the ends of [−Lx,Ux], clipped to [−x,x]. On either side set the corresponding L or U to 1/4 if the immediate neighboring level of H might be the partner, to 1/2 otherwise. For the default level 3 always allow a possible partner. For the other levels subtract the receiving site itself when counting partners. No outcome for the last exchange appears in this rule.

### Short certificate

For all 68 permitted ordered combinations of a,b,c and d,f, including safe overcounts at level 3, the margin is at least x²/32. Put z=(f−H)/2 and w=A(R+D_d+D_f). After removing a factor x the sufficient inequalities for every x in [0,1/2] are

    f=H     L−1/4+xw ≥ x/32 and U−1/4−xw ≥ x/32,
    f<H     −z−1/4−L−xw ≥ x/32,
    f>H      z−1/4−U+xw ≥ x/32.

Each follows by checking the two endpoints. The finite [certificate](metrics/pairwire_plane_cases_001.csv) supplies the levels, offsets and cuts for inspection. Its checking routine forms each inequality from scratch with exact fractions, including the voltage constraints. The factor x is positive at finite populations. Earlier signs and inactive cases have magnitude x. This proves the claim at every n, including small n with no copy of the default type. No slope, table or other resource is fitted.

## Reproduction

Run from the study directory with assertions enabled and a Python 3.13 interpreter.

    python -I -B test_planewire.py
    python -I -B planewire_check.py
    python -I -B planewire_check.py --reverse

[Protocol](planewire.py), [verification](planewire_check.py), [score checks](metrics/pairwire_plane_full_001.csv), [prefix checks](metrics/pairwire_plane_converse_001.csv). The chronological check uses each of 66 three-date histories up to relabeling ordinary sites and adding wholly inactive empty sites. Use 0,1,69 or 10^27 extra inactive sites. Check all eight endpoint sign patterns and one interior error vector per history and padding. This gives 2,376 runs and 35,910 local signed scores counting repeated history prefixes, 688 attaining the stated margin. The separate prefix checks build 174,251 distinct-word examples and 1,022 duplicate examples across k=1 through 9. Both orders agreed in 5.945 and 5.628 seconds. Six unit tests passed. All work is local and synthetic.

Two initial implementation errors were caught before creating the tables. A receiver already holding the token was allowed to test for its own level on the other end. The corrected rule makes that receiver negative whenever marked. A receiver occupying the only neighboring level 1 was initially counted as its own possible partner. Removing it from that candidate count fixes the resulting error. The corresponding small inputs are now permanent tests. The upper bounds and all other gates are unchanged.
