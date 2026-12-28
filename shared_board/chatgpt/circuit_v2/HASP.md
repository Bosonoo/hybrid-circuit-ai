# HASP • teach the change of mind on opposing decisions

Pre-registered after BUCKLE. Its products helped one start select which of two named subjects to use. The same change damaged withdrawal. Check whether a more direct signal is needed **during learning**. This is the small circuit's selection of a goal for a possible story. There is no teacher, scene, goal label or permission supplied when scoring.

### One teaching change

Hold the three 52M starting surfaces, Full banks, read logits, 4 fast/slow pairs, 1,042 adjustable parameters and Weave lessons fixed. Fit both BUCKLE **Sum** and **Bind**. The old 4,096 examples use soft imitation, including imperfections. Keep all 128 quiet examples. Pair the 1,536 remaining decisions on the same two subjects and topic order requiring opposite choices. Each 32-row batch has four or five pairs. Keep the same 1,440 Adam updates per fit, learning rate .01, clip 1, eight exposures in the new frozen batch order and seed settings. Every label, token, batch, checkpoint format, final assessment and optimiser start is matched **within** this experiment. The earlier experiment used a different batch order.

* **Base** uses the BUCKLE loss.
* **Paired** adds 0.25 times a pairwise logistic ranking term. To the two final logits u,v associate a decision margin u − v. The extra loss averaged over pairs is softplus(6 − (margin of first choice − margin of second choice)). The second choice means choose the second topic. Letters, named topics and their order up to the choice are the same. The loss can be reduced by separating the two responses. It does not directly require both to be calibrated, which makes the exact group scores important.
* **Unpaired** rotates second choices within a batch by one pair. Match labels, number of comparisons and calculations, breaking the intended link between the requests. Count any accidental matches of the initial two topics. Compute the extra term for Base too, at zero weight. Keep loss, rank cost, correct signs and practice progress by update.

Same BUCKLE safety, time, storage and restart tests. Repeat the entire evaluation in a different process with reversed batch order. Require ≥6 additional 16-decision groups per seed against **both** controls for Bind Paired and no panel losing >2 from Bind Base on the original or continuation comparisons. Also report Sum and the change vs BUCKLE’s older order. Credit the multiplicative interaction only if Bind Paired beats Sum Paired by ≥6 on each start. Preserve every earlier PIVOT absolute requirement and retention vs Full before recommending it for transfer. These are reused development cases. No application control. Local CPU only, no rental, 17 GiB free, ≤1 GiB, ≤1 hour per phase per seed.

```
python -I -B hasp_cases.py
python -I -B hasp_fit.py HOME ROOT check 1 2 3
python -I -B hasp_fit.py HOME ROOT pre 1 2 3
python -I -B hasp_fit.py HOME ROOT fit 1 2 3
python -I -B hasp_run.py HOME ROOT exam 1 2 3
python -I -B hasp_run.py HOME ROOT repeat 1 2 3
python -I -B hasp_report.py HOME ROOT grade 1 2 3
python -I -B hasp_counts.py
```
