# FLYBRANCH • do separate inputs to a cell help?

Frozen 2026-12-24 06:35:07 UTC after [FLYLOOP](FLYLOOP.md) and [FLYWAKE](FLYWAKE.md). An independent question about the owner's original interest in node shape. The earlier failures stand. This one predeclared variation changes only the order in which the existing central 18 cells pool two excitatory sources and apply a threshold. No extra dynamic variables, labels, clocks, age trace, external inhibit rule or memory. This is a possible abstraction of separate branches, without any claim about the detailed biophysics or anatomy of these fly cells. A general precedent for modelling nonlinear subunits is [Poirazi, Brannon and Mel (2003)](https://pubmed.ncbi.nlm.nih.gov/12670427/), a computational study of a mammalian pyramidal cell.

## Matched experiment

Write I for each cell's external excitatory drive including its learned light gate, F for the simultaneous returning excitation and H for the learned common inhibition on this cell. Within that tick P receives

    A = q I + (1-q) F
    B = (1-q) I + q F
    Ptarget = tanh(max(0, max(0,A-b) + max(0,B-b) - H))

Per-branch resting cost b = 0.04 is an engineering prior on the unit activity scale, chosen before fitting. Both sources can exceed it. This may suppress small stimuli that would otherwise be amplified on a long blank. Standard integration, input, inhibitor, training batches, dynamic state, initialisation, readout, 384 updates, losses and evaluation thresholds are exactly FLYLOOP. Verify the unchanged starting calculation when b=0 for the separated paths. Preserve every FLYLOOP output and use its existing sealed checkpoints again as baselines. No backward change to them.

* **separate** q=1, b=0.04. One subunit for I, the other for F.
* **pooled** q=0.5, b=0.04. Identical arithmetic and a single effective threshold 0.08 on I+F. The total resting cost is matched.
* **shallow** q=0.5, b=0.02. A single effective threshold 0.04. Match separate when only one source is active.
* **blend** q=0.75, b=0.04. Matched overall weight on each source with some interaction in each subunit.
* Also re-evaluate earlier local, scrambled, broad, cut, vector, GRU4 and GRU49 models without learning on the same decks. No other parameter setting. Use a fresh process for each replay and verify ten updates starting at 100. On the trained separate policy, set q=0.5 or remove b separately at test. Report any practice mismatch, zero state, old control regression or unsuccessful replay.

## Held direction test

Use all old panels for retention. A new primary panel uses 64 pairs per task. Rotate the original exam start and any replacement by 3.75 degrees onto another unseen lattice. New distraction headings and independent angular drifts per pair, reversing direction midway through delay. Keep the 64-tick long structure and 20 ms. Add two checks with the identical pattern and 16 or 24 ms per sample. No learning on these tests. Report earlier deviations, initial response to cancellation and any later return above the 0.15 band. The good vector baseline may already leave no room for improvement in clean directional recall.

The practical screening line on every seed is 60/64 pairs per task on all three fresh panels, zero late return after three consecutive quiet ticks in every fresh cancellation and no loss over four pairs on any earlier active task versus the corresponding local result. For a specific branching claim require at least 16 extra pairs of 256 on the new 20 ms panel over **both** pooled and shallow, at least eight over blend and at least 16 fewer with test-time pooling. Use the cheapest equivalent model in case of ties. Passing the screen alone does not justify replacing a better vector or deploying the control.

I predict a resting threshold will help cancellation. I suspect at least one shared threshold will match or beat the separated design. If the subunits fail to add clear value, stop there. Local CPU, seeds 1, 2, 3, USD 0 rental, 17 GiB free safeguard. No matrix download or commitment to scale.

## Twelve fits and 21 existing controls, 24 December UTC

The separate version got all 256 paired cases right on the new test on each seed. So did the pooled, shallow, blended and simple vector alternatives. All five also got all pairs right at 16 and 24 ms on those new headings, with no delayed return after becoming quiet. The old loop got 192/256 per seed at 20 ms. Scrambled, broadcast and cut each got 64. GRU4 got 145/71/125, GRU49 got 197/192/190. Each of the twelve new fits recovered steps 101–110 and the practice stream at step 100, then reproduced all responses at 384 in another process. See [public checker](test_flybranch_public.py) and [bit-level measurements](metrics/flybranch_bits_001.csv).

An intervention on the **same** trained separate fits gave 256/256 at 20 ms after pooling the two inputs but only 192/256 once the resting threshold was removed. This pins the result to the threshold in this setting. There is no evidence here that separating the inputs earns its cost. My predictions about the threshold and shared alternative were borne out. The unfamiliar timing extremes show why the result should stay isolated.

* On the earlier 10 ms fast panel, cancellation scores for separate were 45/35/53 of 64, versus the original 64/32/64. Pooled scored 53/45/60. The change hurt two of the separate fits. The stricter earlier 40 ms speed check on seed 3 had 13/64 cancellations on separate and 64/64 on pooled. At test-time pooling on seed 2 on that schedule, two active tasks dropped to zero. A learned pooled model and an acute perturbation are different tests.
* On the earlier long panel separate and pooled both recovered all cancellations. On the earlier same-duration double sampling, separate got only 36, 63 and 64 cancellations. Even the simple vector had a 39/64 stop result on seed 2 at 40 ms. The scores at extreme rates prevent a general safety claim. Keep the vector as reference. Stop before adding more branches. No device used.

In the original CPU environment, run `python -I -B flybranch_run.py ROOT 1 separate check`. Then `python -I -B flybranch_run.py ROOT 1 controls fit` and `python -I -B flybranch_run.py ROOT 1 controls replay`. Repeat the last two commands for separate, pooled, shallow and blend, then all three seeds. Rebuild with `python -I -B flybranch_scores.py` and `python -I -B test_flybranch_public.py --public`. One slot in each direction of a twin carries one bit within a 128-bit little-endian mask. Only the two successes together count. The published timing sums per controls run cover all seven earlier fits and should not be added seven times.
