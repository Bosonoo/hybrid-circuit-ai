# SAMEFLOOR | Fixed inputs, measured margins

A follow-up on [ALLRIVAL](ALLRIVAL.md) after the [packing test](metrics/allrival_packing_001.csv). The constructions attain the class maximum for each nonempty restricted dictionary of WORDCOVER. What fraction of that gain is present if we keep the actual trained bank and match the margin constraint to that bank?

## Prior information

We know the results of [COATTAIN](COATTAIN.md) and [SPELLRANGE](SPELLRANGE.md). Only 141 of the 1,691 old probes permit any gain by choosing a subset of the actual interruptions, and only six permit at least one percentage point. These facts already restrict the answer. The specific all-change subsets on the six fits and fractions of their matched-margin optima have not been tabulated here. Treat this as a diagnostic on the original histories, with repeated names. It adds no fresh evaluation set.

## Contract

Use all 1,691 eligible decisions on the original six fits. Work with the public CPU replication in the package, using identical fitted tensors or aborting on any discrepancy in the prior prices or certificates. Compute the exact raw prices for the specific subset of incoming words that change every target position including the first stop. Omit empty subsets from the adaptive comparison. A singleton has zero gain identically. Keep counts for both. Verify monotonicity of the two radii on removing words and consistency with the SPELLRANGE subset ceilings.

Before applying a theorem about probabilities, check whether each slot is exactly representable after an additive offset. For slot scores P, its minimum nonnegative mass at fixed differences is sum(P−min P). Let c be the maximum of one and these masses across the entire bank through the stop. If c>1 report this. Scale all old differences in the bank by 1/c for the geometric comparison only. An additive constant then restores total probability one in every slot. This scales each price by c. Confirm by solving the scaled problem directly. Report raw and adjusted outcomes separately.

Use the adjusted initial margin itself for μ. Compute the upper bound for that floor and restricted dictionary, with S the smaller of 32, length and word count. Require every observed difference to be between zero and the corresponding certified limit. The maximum is for a freely designed bank using the same initial margin constraint. We do not require the original learned rows to be generable by the construction.

For nonzero ceilings report how often the adjusted gain reaches at least a tenth of that ceiling. Predict strictly fewer than 5% of those decisions on **every** fit, and at least one strictly positive gain in the combined sample. Both requirements must hold. Retain the counts at one absolute percentage point and a paired comparison of the raw gain before and after restriction. Report the number of distinct initial names contributing, and results separately for each fit. Do not convert repeated decisions into confidence on new users. The calculations concern the possibility of a more robust query with hindsight, not a learned answer or a goal for every reader. A high advance guarantee may rationally leave little room to improve.

## Checks and cost

Use a fresh reversed traversal. Recreate all records from public scripts and ordinary generator inputs. Save signed integers, rates and verification hashes only in the public summaries. Keep checkpoints and transient tensors offline. Set a two hour cap for both CPU passes, 100 MiB of output at most. No payments, accounts or new training. Stop on any prior-trace mismatch, violated bound or ambiguity about eligibility.

## Results and interpretation

All 1,691 COATTAIN prices and proof identifiers matched on six newly regenerated CPU readers. Of the 1,619 decisions with a nonempty restricted vocabulary, 176 had one word. The other 1,443 had a positive matched ceiling. In this last group the median calibrated margin was 0.871522 and the median ceiling 0.013879. In 968 cases a gain of at least 0.01 was possible at the same margin.

| Rule and seed | Positive ceiling | Strictly positive gain | At least one tenth | Larger raw gain | Smaller raw gain |
|---|---:|---:|---:|---:|---:|
| Simultaneous 1 | 246 | 4 | 0 | 1 | 7 |
| Simultaneous 2 | 213 | 5 | 1 | 1 | 6 |
| Simultaneous 3 | 246 | 1 | 1 | 1 | 6 |
| Sequential 1 | 246 | 4 | 1 | 2 | 6 |
| Sequential 2 | 246 | 8 | 2 | 3 | 10 |
| Sequential 3 | 246 | 2 | 0 | 0 | 4 |
| All | 1,443 | 24 | 5 | 8 | 39 |

Both predictions held. The last two columns compare the raw difference upon removing words, across all nonempty sets. Each critical fraction was nondecreasing. Their difference could move either way. The 1,443 observations span 123 names. Gains were strictly positive for 11 names and reached a tenth of the ceiling for three. No case gained a full percentage point in the restricted comparison, either raw or calibrated. In the earlier full comparison two did.

Scaling was necessary on three decisions using the same Sequential 2 bank. The largest c was about 1.000000004891. The largest gain was about 0.008721, but the largest ceiling fraction (about 39.285%) occurred elsewhere, Sequential 2, account 44, side 1, role 0. These are identified by exact arithmetic before rounding. High expected or learned performance is not implied. Large differences can indicate a weak precommitted guarantee.

### Verification

[Driver](samefloor.py) · [Unit checks](test_samefloor.py) · [Full-precision summaries](metrics/samefloor_summary_001.csv)

```text
python -I -B test_samefloor.py
python -I -B samefloor.py
python -I -B samefloor.py --work WORK
python -I -B samefloor.py --work WORK --reverse
```

The first two commands use the supplied tables and standard library. WORK is the parent of the six open ROWLOAD fits. First create those fits using [ROWLOAD](ROWLOAD.md). The final two commands took 51.087 and 54.558 seconds. Fresh-process reverse traversal reproduced every file. All five tests passed. No new charge. Each trial file records the raw prices as critical fractions, a scale, and two arithmetic proof hashes. Recompute the adjusted fraction at raw radius r as r/[r+c(1−r)]. The adjustment can also be checked by recomputing prices on the scaled bank.
