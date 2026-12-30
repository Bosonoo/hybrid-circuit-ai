# TURNWIRE | Can a constant 50 percent hide a reversal?

30 December 2026 UTC. A **post hoc diagnostic** of [PINWIRE](PINWIRE.md), leaving all primary histories, limits and gates unchanged. After seeing the initial traversal of the fitted finite tests, before checking larger sizes, we found two combinations of fit and order for which all the pairwise directions at n=1536 were opposite to the limiting bias. They were Slots 104 at order one and Tied 110 at order three. The other 94 combinations in the new set had all directions aligned. The score on every combination was exactly half of the pair choices. This leaves open what happens between the observations and the limit.

For the two exceptions evaluate every binary history from n=1536 inclusive to the uniform [FADEWIRE](FADEWIRE.md) sign threshold, joining the proof for the remaining tail. Preserve the original real interpretation of the binary32 weights. Work with the raw logit of the first candidate minus that of the second, before correcting for parity. Retain the four strict states below −0.000001, negative within tolerance, positive within tolerance and above 0.000001. If an exactly bounded zero occurs label it separately. Keep any unresolved interval. Measure each transition point, the first population after the grid with a different fraction of correct comparisons and the last exceptional size. Include all changes even if the pair direction returns. A constant fraction across several populations does not imply constant winners. Make no claim of an absence of reversals outside these two cases.

Use the centered arithmetic of [TIDEWAY](TIDEWAY_SUPPLEMENT.md), subdividing multiplicative intervals before bisection on integers. Retain every certificate leaf and recompute every resolved transition endpoint with the high-precision independent path. Budget at most 8,000 boxes per binary history and one hour for each traversal, retaining the 17 GiB storage floor. Traversal order can be reversed. No new fits, paid service or sensitive data. Only a completed matching reversal can support exact transition claims.

## Supplementary calculation and additional question

Exploratory on 30 December UTC. In a trial on Tied 110 history zero, the secant range over just n=1,536 and 1,537 had width about 0.000239. This makes it worth supplementing the first search. Retain that search's result or cutoff. Use a separate cap of one hour per traversal, 64 attempted Taylor models and 8,000 combined probes and attempts per history. A model here is a polynomial enclosure of the same network over a range of reciprocal sizes. Use polynomials through degree eleven plus an additive remainder without a known power, outward rounding, an interval for the twelfth normalized derivative, and bounds on all discarded products. Keep the sampled transition checks and a separate reverse traversal. This choice followed trials with orders 3, 5, 7 and 9 on one history. A decimal reference check originally used a 28-digit product against much finer bounds and failed before writing any table. It now compares the exact rational represented by the stored Decimal. A unit test reproduces this arithmetic pitfall.

After the forward polynomial pass we asked if getting both comparisons right on an interval for Slots 104 would also amount to selecting the right site at every step. For each accepted polynomial domain recompute every intermediate state, retain the same final pair polynomial exactly and compare the correct site with **every** competing site at each scored step, including the background. Use the same strict tolerance. Bisect to resolve as needed with the same budgets per history and direction, separately from the earlier search. Save every unresolved result. This supplementary question covers the integer bands up to, but excluding, each sufficient tail threshold. The original tail check concerns only the sign comparison. Neither a complete visit nor a decision beyond that comparison is inferred from it.

## Original traversal cutoff

The initial method did not finish. In forward order the two Slots settings recorded 28 and 24 probes (17 and 15 leaves), reaching 12.009 s before further checks. On Tied 110 the code reached the 3,600 s guard during the first history. It terminated before emitting a complete set of tables. The dependent reversal did not run. Neither partial result is used for a range claim. The implementation remains [available](turnwire.py) with the registered guard. The original computational comparison failed. The results below are from the later polynomial calculation with its own matched reverse traversal.

## Complete supplementary results, 30 December 2026 UTC

**All counts are on the two selected exceptions.** They do not estimate prevalence in new fits. There was no new training. The supplementary Taylor traversal finished in 233.448 s forward and 232.222 s reversed, 18 models attempted, 14 accepted, 182 coefficient and error rows, 287 integer subintervals and 124 comparisons with a second computation at selected sizes. The [resulting ten ranges](metrics/pairwire_turnjet_ranges_001.csv) include each tolerance transition. All intervals were resolved. End 0 means unbounded above. Letters p and m mean strictly positive and strictly negative outside the tolerance, a and b are the two near-zero states (positive and negative respectively), z is exact zero and u would mean unknown. A change of sign within the tolerance does not count as a success.

* Slots 104 at order one goes from one of two correct comparisons through 3,569, to two of two from **3,570 through 4,321**, then one of two from 4,322 onward. That is 752 consecutive populations with two wins.
* Tied 110 at order three goes from four of eight to two of eight on 3,240–3,266, back to four, then to two on 3,444–3,472 and back to four from 3,473. On 3,267–3,443 all decisions alternate with the lowest bit of the index. This does not establish that a model unit reads that bit.

### The third competitor

The later all-site calculation reproduced the entire polynomial of the original pair while measuring all prefixes. It resolved 14/14 finite domains in 142.501 and 132.623 s. Two separate tail passes in 13.324 and 13.128 s resolved all 62 prefix comparisons. They start at 65,536 and 8,388,608 for the two fits. None of the ten last-step full decisions were correct anywhere from n=1,536 through infinity. [Finite](metrics/pairwire_turnall_panels_001.csv) and [tail](metrics/pairwire_turnall_tail_001.csv) proofs are separate. The finite endpoints also reproduce all 20 sequences of binary64 decisions.

We subsequently measured [the rival intervals](metrics/pairwire_turnall_margins_001.csv) to distinguish a strict loss from a possible narrow win. Positive means the rival beats the requested site. Logits include the scaling by 12. Endpoints are integers in units of 2^−160. Each is a proved enclosure, not an estimate of frequency. [Masks](metrics/pairwire_turnall_witness_001.csv) retain one letter per type. The requested site has t, h means strictly higher by more than the tolerance, l strictly lower by more than that tolerance, and u means neither relation has been established by that enclosure. The goal index is 2r plus the parity of the number of set bits of j. Index 2r+2 denotes an inactive site. There are 24 ranges across the ten histories including their tails, giving 176 intervals against rivals.

For Slots 104 every unmarked background copy beats the requested site by more than **3.92**. For Tied 110 the member of the starting pair without the initial token, index 1−(j modulo 2), wins this comparison by more than **0.009**. These witnesses apply to the full integer range from 1,536. Neither claim requires the competing site itself to be a unique overall winner. The full export with all intervals took 133.293 and 132.546 s. Earlier checks without the complete export found the same signs. Three comparisons on the same settings do not contribute new fits.

### Reproduce

Use WORK from the [MIDWIRE refits](MIDWIRE.md), in the study directory with the archived score tables. The first command checks the archived coefficient arithmetic, the integer coverings and the pressure records. Then use the four model-dependent lines twice, adding --reverse to each on the second pass. Both passes check the same table bytes. Keep assertions enabled.

```
python -I -B turnwire_digest.py
python -I -B turnwire_refine.py WORK rep
python -I -B turnwire_all.py WORK rep
python -I -B turnwire_tail.py WORK rep
python -I -B turnwire_witness.py WORK rep
python -I -B test_turnwire.py
python -I -B test_turnwire_model.py
```

The separate [exhibit program](smoothwire_exhibits.py) reconstructs nineteen tables and four numerical figure series using the archived measurements. Thirteen unit tests passed, including tampered-input checks. It can also compare them with a supplied figure specification. Figures are author-review material. No actual trained parameters, owner records or screen data are released.
