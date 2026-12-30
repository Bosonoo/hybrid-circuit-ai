# TILTWIRE | How much of a change in sign is due to equal execution odds?

Secondary sensitivity calculation on [WEIGHWIRE](WEIGHWIRE.md). Register separately before opening the 72 new scores. No change to any primary endpoint, timing, fit, size, stop rule or denominator in that study. Preserve the six-site checks and include every fit. This calculation uses public decisions only, no new fitting or data.

## Reason for a sensitivity check

At the first affected sizes for Tied starts 101 through 112, changing only tick 5 improves the average fraction of types solved by 1/108 but changes average performance on labeled trials with at least one move by -41281/1336608. The trials used fair execution flags. Did a particular choice of flag frequencies cause the reversal?

Here is a retrospective observation. Every changed type in that comparison had both pairs execute. Keep each start's selected size and change the pair of execution flags to independent trials with success probability q, where 0 < q <= 1. Within a site count n let H be the number of newly successful labeled moving outcomes with both trades real minus the number newly lost in that class. The per-fit conditional change is

    q H / ((n-1)^2 (n-q)).

Upper bound the mean change divided by q by replacing q in the denominator alone by 1 for positive H and 0 for negative H. For the twelve old Tied fits this gives -5845823/110073600. In particular the adverse conditional sign holds at every q. The change for equal probability of each of nine pair configurations with the modified flag law is 4q^2/108. This is exploratory, on the same old decisions as the original observation.

## Fixed additional reading

Keep uniform sampling of each real or imagined unordered pair among the M=n(n-1)/2 possibilities. Change the independent execution probability on both dates together. Use the same q on every trial in a comparison. For each fit and designated size, subtract the ordinary complete indicator from that under the tick-5-only intervention, on each of 36 types. Always score the opener and both decisions. Hold the model, cases and selected n fixed. There is no averaging over q. For 0 < q <= 1 compare these laws.

* Configurations. Choose one of nine pair configurations with equal probability, then sample the flags. Each type with k real flags has mass q^k (1-q)^(2-k) / 9.
* Labeled. Replace the configuration probability 1/9 by the multiplicity of the corresponding labeled case divided by M^2.
* Movers. Condition the labeled law on at least one move of the token. Multiply a moving case's labeled mass by n^2/[4q(n-q)]. Set the rest to zero.

In all laws give each start equal weight after computing its own change. At q=1/2 require agreement with all corresponding WEIGHWIRE values. At q=1 require the movers result to equal the restricted two-execution comparison. Retain limiting signs as q approaches zero but do not assign a conditional probability at zero.

Test whether the configuration change is strictly positive and the movers change strictly negative throughout 0 < q <= 1 on **all 36 new Tied starts at their selected sizes**. Neither a zero nor a partial interval counts. Report the labeled result too, both cells and all three consecutive blocks separately. Include fixed twelve and fourteen as secondary readings. No reselecting q or a block to improve the result. The additional reading cannot rescue a missed primary comparison. A particular frequency change can be informative without evidence for a general effect.

## Verification

Use rational polynomials. The configuration and labeled comparisons have degree at most two in q. The conditional one is a sum with positive denominators n-q and numerators of degree at most one after removing the common factor q. Clear each distinct denominator once. Check for zeros through the whole interval including the right endpoint. Independently evaluate the expected change from individual labeled counts. Require all predeclared comparisons, integer/rational signs, reverse traversal, and no dependence on results from the neural refit code beyond the fixed public output letters. Keep inconclusive cases. Use a local CPU and at most fifteen minutes per direction, no billed work.

## Check the earlier values

With no model or additional data, run these from the project directory.

    python -I -B test_tiltwire.py
    python -I -B tiltwire.py --earlier
    python -I -B tiltwire.py --earlier --reverse

The seven tests include two roots near zero, repeated roots, endpoint factors, a positive polynomial with changing coefficient signs, direct enumeration at seven sites and replication of the original observation. Twelve old curves, including the separate fixed-width diagnostic, have their signs on the open interval decided without interior zeros. [Values and signs](metrics/pairwire_tilt_previous_signs_001.csv) and [coefficients](metrics/pairwire_tilt_previous_polynomials_001.csv). After the new tables are released omit --earlier to include them as well.

## Results after scoring

30 December 2026 UTC. [Signs](metrics/pairwire_tilt_signs_001.csv) · [Polynomials](metrics/pairwire_tilt_polynomials_001.csv) · [Interior zeros](metrics/pairwire_tilt_roots_001.csv) · [Original observations and methods](WEIGHWIRE_RESULTS.md).

**The change of sign at the first affected size did not reproduce.** The three changes for the new 36 Tied fits are strictly positive for every 0 < q <= 1. This holds in each of the three consecutive blocks too. The same conclusions hold for Slots. The earlier Tied comparison really did have a positive change by configurations and a negative one by movers throughout that interval. Equal odds were not the source of the difference between these two samples.

At fixed fourteen, the two signs of interest in Tied are opposite for every 0 < q <= 1. This is a secondary result. The exact changes as fractions of complete histories, averaging over 36 starts, are

    configurations     q(28−21q)/324
    labeled            q(2934−3395q)/(637·36)
    movers             −131q/[13·36(14−q)].

The first stays positive and the last negative. The middle crosses zero at 2934/3395. At that same size in Slots, the configuration change switches at 6/19, the labeled change at 1001/1854, and the movers change is always negative. At twelve sites the overall Tied configuration and labeled changes start negative near zero and switch to positive near 0.085992 and 0.044651 respectively. These checks concern fixed histories with altered probability weights. They do not predict training on a different distribution.

Eighty-four curves including the earlier twelve. Twelve isolated roots in the open interval across all groups and laws. For an exact rational midpoint root the bracket has zero width and the two recorded endpoint signs are zero. The one such bracket here is at one half for configurations in the first Slots block at fixed fourteen. Other brackets have width at most 2^−45. Both traversals gave identical signs, coefficients and intervals. Run `python -I -B tiltwire.py` and repeat with `--reverse` to compare both phases with the archive.
