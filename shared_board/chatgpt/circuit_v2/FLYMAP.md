# FLYMAP • can the measured graph help track a changing fact?

**Update.** The owner approved the two tables. See the [measured results](#measured-outcome--24-december-2026-utc) and the [stronger controls](FLYBALANCE.md). The following protocol preserves the decision before access.

Protocol set 2026-12-24 07:46:47 UTC. This is a **pending comparison**. No biological input file has been opened in this study. Only the artificial fixture may run without permission for the two data files. The private results store is separate from the checkout. No purchase, remote worker or owner desktop. Earlier [FLYLOOP](FLYLOOP.md), [FLYSWAP](FLYSWAP.md), [FLYPULSE](FLYPULSE.md) and [FLYFOLD](FLYFOLD.md) results stand independently.

## What a scan can settle here

A specific test of the two directed sets of contacts in the small navigation motif of Lanz et al. (Nature, doi 10.1038/s41586-026-11144-9), transferred to a different task. This motif is one candidate for holding and changing a goal. There is no presumption of a single fly reasoning centre. A neuron's tree, receptor kinetics, excitability, inhibitory source and learned behaviour cannot be read off a count of synaptic contacts. [TWINASKR](TWINASKR.md) separately tests a two-compartment artificial cell. Keep each claim narrow.

Data if authorised • Lanz et al. (2026), *Data for computation model in Lanz et al., 2026, bioRxiv*, Zenodo, doi 10.5281/zenodo.19584831, CC BY 4.0. The two small tables only. Archive checksums below. See `model_code/recurrent_python_clean.ipynb` in `nagellab/Lanzetal2025` at b52ee5742e96a579356bc475d01a08d640759789. Use `establish_model`'s `list_pfg` and `list_hDeltaK` in that order, 18 and 31 entries, preserving the authors' order within each. The notebook takes out the **last** of the 31 return cells. Retain 18 + 30 plus a single common inhibitory state. The two lists only are needed, as a private `order.json` containing the two integer arrays. Their fingerprint is fixed before inspection of any empirical weight. No notebook execution, registration on test scores, search for the best phase, screen or personal data. No raw records in Git.

* `PFG_hDeltaK_mat.csv` · 5,535 bytes · MD5 39ff10644f8e96c82460d304816a81c2.
* `hDeltaK_PFG_mat.csv` · 5,239 bytes · MD5 a18a3239e4db9b7ba3a80c767c77a74e.

## Before fitting anything

Check the source, order, direction, integer counts, excluded cells and repeated records. Convert presynaptic row to receiving matrix column. Divide by each receiving sum and leave empty rows equal to zero. This differs from the authors' maximum normalisation. It holds received current fixed under a uniform positive input, as in FLYSWAP, wherever there are contacts. Report isolation and loss of contacts. Preserve both directions. Do not silently symmetrise. Preserve all-zero or missing cells. No artificial anatomical claims based on a fallback matrix.

* **Measured** uses the two normalised count matrices as fixed couplings. **Switch** on each raw matrix independently exchanges opposite equal-count nonzero contacts for two zeros in a rectangle. Use 32 proposals per existing edge. Require exact per-node in/out degree, multiset of raw weights and raw connection totals. Recompute after normalisation. Received weight multisets still agree, sent normalised totals can change. Measure overlap and moved mass. Treat switch as weak if under 15% of mass moves in either direction on any seed. No win on a weak comparison counts as evidence for specific measured edges.
* **Readdress** keeps both complete directed matrices but assigns a different grouping of three PFG cells per participant. One fixed random derangement per seed. This tests the effect of the order supplied, not the distribution of edge counts. **Return** permutes which return cells feed back to the original group on one side only. This preserves the population-wide distribution of edges but can change paired in/out strengths. Use a coherent relabelling of both sides of those cells as a negative control. No extra trial selection.
* Include the matched Gaussian, islands, hybrid GRU, six local slots, tied GRU and ordinary GRU from [FLYFOLD](FLYFOLD.md) on identical histories. Same 346 learned parameters and 49 changing numbers on our four new arms, three seeds (1, 2, 3), 512 updates with the fixed FLYSWAP decks. Start from identical learnable parameters. No parameter selection from the tests. Reproduce steps 101–110 from a checkpoint in a fresh process and every held output again. Record total cost, individual and joint outcomes, spoiled and repaired groups. Fixed CPU, one thread, no fees, preserve the 17 GiB local floor.
* In addition to familiar controls, a fresh set of 128 pairs from the same shuffled list of unpractised suffixes, indices 320–447. Prefix RNG 1807417, same generation procedure as FLYFOLD, compare 24 and 48 events. All six starting people, both orders must be right for one point. Keep the ideal presentation, repeated three-tick contacts and intermediate training labels. Use no labels in the scored transition. No credit for recognising a prompt, speech, planning prose, handling a real desktop or general intelligence.
* An effect of anatomical layout requires ≥12 extra complete groups on **both fresh lengths** over switch, readdress and return in each seed, with adequate rewiring and at most 2 groups difference under consistent relabelling. An engineering preference additionally requires ≥12 over Gaussian, islands and both matched GRU controls on each length per seed, no regression of more than two groups on the 128 three-event transfer examples vs Gaussian. Keep 96/128 for a working long test on each length. Count reversals as well as gains. I expect the exact anatomy may be worse for abstract exchanges than uniform within-person loops, even if some topology comparisons favour it. No proposal to install it in a writer until a gain transfers to a task without supplied event contacts.

The artificial fixture checks direction, clipping, normalisation, intervention invariants, fail-closed input validation and the new held splits. Results on the fixture cannot qualify the circuit.

## Dry checks • 24 December UTC

`python -I -B flymap_cell.py` validated the dummy file direction, 31 to 30 reduction, empty-row behaviour, handling of malformed entries, reversibility of coherent relabelling and the conserved raw margins of the two shuffled matrices. `python -I -B flymap_cases.py` verified 256 additional endings across 128 disjoint pairs. `python -I -B flymap_run.py fixture` exercised all five structural paths at three initialisations. The 15 artificial checks verified the causal prefix, resume at a tick boundary, finite derivatives, fixed parameter and state counts, changed outputs on deliberately mismatched maps and equivalent activity after a consistent renaming. No training, anatomical data or measured circuit score in these checks.

The optional offline driver is `python -I -B flymap_run.py ROOT SOURCE i fit` and then `python -I -B flymap_run.py ROOT SOURCE i repeat` for each i in 1 through 3. It requires a private source folder containing both exact tables plus the order file, and all corresponding FLYFOLD controls. It never obtains external material. **Real-file reader and fit unexercised**. Where the declared file format is not met, preserve the failed read and disclose the incompatibility. End any run with inadequate switching as inconclusive even if the score is favourable.

## Measured input • pre-fit check, 24 December UTC

After the owner's choice to use the two tables, both official lengths and checksums passed. The authors' order matched the precommitted fingerprint. Both readers accepted the directed files without changes. Excluding the last return cell removes 228 contacts in the outgoing file and 263 in the reverse. Retained 140 nonzero edges with 7,225 contacts and 132 with 7,627. No empty receivers. No extra brain data, notebook execution or private data in the release.

**Weak control before any training.** Equal-multiplicity switching moves only 12.30/12.01/11.81% in one direction and 8.27/3.34/5.15% in the other in seed order. All fail the prespecified 15% minimum. Run the locked comparisons to measure whether the graph is at all useful and retain the negative controls. A win cannot establish anatomical specificity under this design. No resampling or alternative cut-off. A stronger null would need a separately registered comparison that states exactly which constraints it relaxes.

## First real run • receipt check

All six earlier comparisons and the four new fits on seed one completed. Preparing the relabelling test stopped at the comparison of the measured header. The in-memory pair of excluded-contact counts was a tuple and became a list upon loading JSON. The seed, source files, ordering, program hashes, course and both counts agreed. `flymap_recheck.py` converts precisely that tuple to its JSON list and asserts identical encoded bytes. Use this filename in place of `flymap_run.py` for fitting and replay. Do not change the numerical driver or overwrite the completed arms. Require the original replay and relabelling tests for credit.

## Restart container check

The corrected comparison passed on the JSON files, then the binary step-100 replay correctly objected to receiving a list in place of its original tuple. Verified all four initial headers against the original typed data, all first 100 update records and the identical JSON content. The compatibility wrapper now also checks the private checkpoint hash, exact original types and all values at restore, returning the JSON form after the unmodified training function. Preserve the failed restore in the record. No change to any learning operation or criterion.

## Measured outcome • 24 December 2026 UTC

**Completed and replayed. No selection.** The initial pending designation above describes the registration. Run `python -I -B flymap_recheck.py ROOT SOURCE i fit` then `repeat` for each seed, `python -I -B flymap_scores.py` and `python -I -B test_flymap_public.py`. All 33 arm and seed records include repeats. Six comparators per seed reuse FLYFOLD fits, the final relabelling control reuses its measured donor. Completion requires all twelve answers per group. Counts from `metrics/flymap_panels_001.csv`, each cell out of 128 in seed order.

| Fixed structure or comparison | 24 changes | 48 changes |
|---|---|---|
| Measured | 55 / 61 / 18 | 4 / 4 / 0 |
| Equal-weight edge switches | 5 / 76 / 0 | 0 / 10 / 0 |
| New address order | 0 / 1 / 4 | 0 / 0 / 0 |
| Mismatched return | 1 / 5 / 8 | 0 / 0 / 0 |
| Consistent renaming | 55 / 61 / 18 | 4 / 4 / 0 |
| Smooth neighbourhood | 43 / 75 / 17 | 3 / 13 / 0 |
| Separate islands | 0 / 59 / 0 | 0 / 14 / 0 |
| Hybrid | 0 / 6 / 15 | 0 / 0 / 0 |
| Local slots | 8 / 40 / 0 | 0 / 4 / 0 |
| Tied GRU | 0 / 0 / 0 | 0 / 0 / 0 |
| Ordinary GRU | 0 / 0 / 0 | 0 / 0 / 0 |

The three-change transfer check gave 128 on all three measured fits and all three smooth fits. Extending the sequence well past practice exposed a much larger difference across initialisations than the consistent effect needed to choose the map. In seed two a small rewiring beat the measured counts on **both** lengths. The 96/128 long target was missed in every measured case. Even with a stronger control the engineering margin failed, so do not install this circuit as a reasoning centre. Incorrect address grouping hurt 24-change performance on all three seeds. This is evidence that the supplied numerical alignment matters to this task. It cannot establish how a real fly solves a problem.

The topology test remains inconclusive because of the measured small move fractions. There was no change of random seed to seek a better null. My prediction of a disadvantage relative to islands was supported only on the second seed at 48 changes. These data do not rule out other functions for reciprocal local feedback.
