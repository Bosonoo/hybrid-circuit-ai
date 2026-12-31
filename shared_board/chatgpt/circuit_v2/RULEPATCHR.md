# RULEPATCHR | A held replication of exception retrieval

31 December 2026 UTC. The plan is fixed before generating the new tables, new masks or any model output for this replication. All results in [RULEPATCH](RULEPATCH.md), including [the retrospective finding](RULEPATCH_AUDIT.md), are known. This check targets the latter observation at its first endpoint. The earlier failure on simultaneous near-perfect rule transfer and exception access stands. No change to the earlier plan.

## Claim to test

Two copies with the same initialization are taught the same rule with opposed arbitrary exceptions on 23 cells. Some of these exceptions may be recoverable in **both** copies using parts of recurrent states from **any** common legal set of unseen sources. We predict that the number of such exceptions will exceed the best total obtainable under an alternative state partition or training without weight decay, even with favourable selection of the sources for the alternatives.

For one table, start and condition let h(i,M) be one if both versions reconstruct their own exception i for source matching M, zero otherwise. Each M is a perfect matching in the monitoring graph. It chooses 23 cells (one per row and one per column), serves every target simultaneously and is shared across both versions. Each version retains its own activations and readout. No target cell is eligible as a source. The first source shares the target row and the second its column. A tie, defined by a top-two lead at most 0.000001, always misses. Write

```text
F = sum_i min_M h(i,M)     count a fixed subset that always succeeds
W = min_M sum_i h(i,M)     count correct answers in the worst complete matching
B = max_M sum_i h(i,M)     count correct answers in the best complete matching
```

F need not equal W. Each subset may vary by fit. For a proof of the order and a worked example see the earlier [analysis](RULEPATCH_AUDIT.md).

### Primary decision

Cross three new tables with three new starts. Main is the original integrated/delayed partition, the integrated coordinates taken from the row donor, the delayed coordinates from the column donor, with weight decay 0.2. Each of **35 controls** may select its own best matching. Set D = F(main) minus the maximum B over these controls, within a table/start. Predict **D at least 1 in each of nine comparisons**, with all 36 networks attaining 300/300 correct uninterrupted practice decisions. One tie, reversal or practice miss fails this prediction. No pooling, trimming, binomial test over assignments, repeated trials counted as independent, or convenience selection of a median.

Also report the stronger comparison min F(main) over the nine against max B(control) across all nine. Reaching this stronger separation is not required. Report the comparison restricted to the original three controls to distinguish fresh data from expanded controls.

### Prespecified challenges

1. Count as a failure any exception where either donor would already give that copy's desired answer unaided, in either copy. Retain denominator 23. Report F, W and B again for this strict definition. Report comparisons using F(main) and W(main) separately against the largest strict B(control). Report how many exceptions never, sometimes or always have such a copy opportunity across matchings, and how many ever admit a strict success. Make a claim of separation after this exclusion only if the corresponding strict comparison succeeds in **all nine**. A primary success on its own cannot support that claim.
2. Compare main with the reversed native mask, with the eight random masks and their reversals at decay 0.2 and with the native mask at zero. Retain all 36 conditions, including the others at zero. Also report main against random cuts alone at decay 0.2. These comparisons share fits. The masks do not exhaust the possible partitions.
3. Check held rules on the 114 intact cells and practice exceptions in each model and jointly without intervention. For each held cell score whether any permissible local donor pair yields both correct answers. Summing these bits gives an upper bound for any common matching. If the sum reaches 103 this bound is inconclusive. No confirmation of rule transfer will be inferred from these maxima. Report the 23 exception labels and the corresponding supports, including failures.

## Draws and exclusions

The fixed seed key is the public Git commit `b6394d5ee26939866882e90a10b833a514097f67`. Define seed(kind,i) by the big-endian integer represented by the first eight lowercase hexadecimal digits of SHA-256 on the ASCII string key + "/" + kind + "/" + i (i in decimal without leading zero). Use kind table with indices 0 through 99 in order. Accept the first three with a balanced transversal on the 300 practice cells **and** a perfect matching on the 115 monitoring cells. Both requirements concern only geometry. List all rejected indices and reasons. No screening on the number of matchings, label assignments, parameter values or outcomes. Use kind start for indices 0 through 2. Stop on a collision with old or new training seeds, or if the prescribed draw cannot be made.

Generate every table and exception pair exactly as in [the first experiment](rulepatch_cases.py). Use CPython 3.13 Random, with assignment offset 146100, including the 10,000-pair draw limit. Fix two original partitions using [the original masks](factortable_layout.py). Add seven with kind mask and indices 0 through 6, each using the first 64 entries in Random(seed).sample(range(128),128) as the row donor. Include the complements of all nine cuts. Stop on a duplicate. The 18 orientations by two decay values give one main and 35 controls. Publish draw and mask commitments before training.

## Implementation and stopping

Repeat only the initial 8,000-update endpoint. Use the same [small circuit](grover_run.py), 22,144 parameters, the same full batch of 300 per fit, same two layer widths of 32, optimizer, clipping, decay conditions, restarts and fixed 25-update sampling as [the preceding fits](rulepatch_train.py). Record checkpoints at 0, 100, 2,000, 4,000, 6,000 and 8,000. Test ten optimizer steps at 100. All four versions per start and table finish before any evaluation of held outcomes. No adaptation to the observed curves. Train one local CPU worker with the private scratch and below-normal priority checks of [FACTORTABLE](factortable_train.py). Stop at 3 hours of training, 220 MiB of new training files or 17 GiB remaining locally. Allow two hours and 250 MiB scratch for measurement. No external data, paid resources, device control, uploads of model states or owner material. A cutoff is incomplete.

Use the identical query and intervention operations. Verify both directions of every ordered source pair including the diagonal. Repeat in reverse traversal in a fresh process. Compare all input, curve, state and result hashes and initial weights across versions. Recount extrema with a second implementation or independent finite certificates, including all pairwise extension decisions. Verify feasible lower and upper witnesses and compare reduced synthetic problems to direct enumeration. A discrepancy stops reporting pending diagnosis. Publish code, panel commitments, decisions, control scores, timings and earlier losses, without checkpoints. This replication is independent of the observed fits but uses the same generator and training implementation. It is not an external laboratory replication or an architecture comparison.
