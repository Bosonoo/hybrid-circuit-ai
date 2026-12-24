# WINGCASE • why does a picture lesson get lost?

Frozen 2026-12-24 08:42:15 UTC. A new frozen-state diagnostic motivated by a suggestion in [the work list](MEMORY_WORK.md). The navigation ring and a biological neuron's branching geometry are separate questions. A different fly circuit motivates this one. [Lin et al.](https://www.nature.com/articles/nn.3660) found that feedback inhibition affected sparse activity and discrimination of similar odours in flies. This motivates testing interference. It gives no expectation of a numerical result on the writer or on images.

## Starting point

The [SIGNPOSTR](SIGNPOST.md) signed learner records a selected-minus-other image trace, gets positive or negative visual feedback on its **own** choice, learns four unrelated pairs then sees the original pair on different sides. New drawings gave 79 / 87 / 92 of 128 correct groups with distraction, down from 125 / 128 / 128 after just the first lesson. The matched GRU comparison scored 82 / 86 / 87 in the distracting condition. Each group requires correct clicks for opposite teaching histories and both layouts. Both use the same feedback optics, earlier hand with an externally computed error vector, fixed display and forced practice schedule. These are ideal binary icons, graded clicks and small trained couplings. No biological graph and no extra supervision or change to any trained model here.

## Frozen comparisons

* Use both verified SIGNPOSTR contrast learners, signed and GRU, seeds 1–3. Recreate the crowd trials for the old and new image sets. Run for real from rendered pixels and compare every card, memory, feedback and action receipt. Leave the original scripts unchanged. Require the original weights, examination and exact numerical replay, then a second process with reversed test order. Existing local CPU, 17 GiB safety floor, no device work or fees. No new training. Primary panel is **new**. Same histories across arms. Report all.
* Capture actual eligibility, outcome mark and memory transitions without changing the policy. Keep each original pair's two encodings fixed for the examiner, ordered correct then rival. Use the difference d = (14 / 32) × (correct − rival). The signed raw logit gap is d · M. Decompose the change from one write as d · ((r − 1) ⊙ M) plus d · b. For signed r = 1 − rate ⊙ abs(key), b = rate ⊙ key ⊙ proposal. GRU r = keep and b = (1 − keep) ⊙ proposal. Use the actual outcome gate and zero the change on missing feedback. Recompute gates and check component identities, old and new gaps and the archived scores within 0.00001, all moves unchanged. Determine positive, negative and unresolved with ±0.000001 as the tie zone. Preserve the actual argmax convention when replaying clicks.
* Also propagate just the original post-lesson memory through each observed hold r. Its final contribution plus all later deposits attenuated through the subsequent holds must reconstruct the final gap. No new evaluation inputs. This is a fixed-trace calculation. Later gates depend on the original history. The isolated contributions cannot be interpreted as the outcome of truly disabling writes.
* Separate failures already present at lesson one, the first positive-to-nonpositive transition, later recovery, and failures of actual execution despite a positive read. Track the absolute cosine of the first difference with the actual subsequent write key. Within every held history compare the highest and lowest overlap lessons for immediate margin damage. Keep earliest ties. This measure can miss effects from activity-dependent gating. The shared cue is a diagnostic, unavailable as a protection rule at test.

## Predictions and decision

I expect the first record, considered in isolation after the four holds, still favours the right choice in at least three quarters of signed histories that start positive and end nonpositive. Require at least 20 such histories per seed. Require actual preservation above zero on at least 75% of those losses for a consistent interference signal. For the simple similarity hypothesis require the highest-overlap lesson to cause a larger immediate decline than the lowest in ≥60% of comparable histories on each seed, excluding equal overlap. I doubt that second threshold is met. Keep signs, repairs and the physical click loss separate. Broad interference would motivate testing sparse activity at equal width and with opposite changes and old skills retained. A negative similarity result would count against triggering protection by that quantity alone. No inference of a general processing centre, better writing, a unique electrical advantage or a reason to scale.

## Frozen reconstruction • 24 December UTC

Run `python -I -B wingcase_run.py ROOT 1 check` in the original SIGNPOSTR environment, substituting the private data folder for ROOT. For each seed i in 1 through 3 run `python -I -B wingcase_run.py ROOT i exam` then `python -I -B wingcase_run.py ROOT i replay`. The first attempt used a CPU-only build whose version string failed the earlier hand's engine identity check. No measurements from that attempt. I left the check intact, switched to the original build and still used only CPU computation. The single check and all six processes passed. Rebuild via `python -I -B wingcase_scores.py`. Recount via `python -I -B test_wingcase_public.py --public`. The maximum reconstruction discrepancy on the 12 conditions was below 0.000001. Numerical receipts and visual actions agree with the archive.

|New images, out of 256 individual histories unless stated|Signed 1|Signed 2|Signed 3|GRU 1|GRU 2|GRU 3|
|---|---:|---:|---:|---:|---:|---:|
|Initially positive|250|256|256|250|256|256|
|Lost the positive lead at some point|53|49|44|60|54|59|
|Recovered by the end among those|7|8|8|17|12|18|
|Ended without the original lead|46|41|36|43|42|41|
|Original held contribution still positive in those losses|46|41|36|37|33|35|
|Larger decline from the most overlapping write than the least overlapping|119|126|125|127|139|130|
|Final positive lead but incomplete physical delivery|3|0|0|3|0|0|
|Complete groups of four clicks, out of 128|79|87|92|82|86|87|

Both predictions held on the declared new panel. In 123 of 123 signed losses the surviving part of the original record still favoured the intended picture, but the sum with later deposits did not. The GRU did the same in 105 of 126. The overlap test gave 370/768 signed and 396/768 GRU, both short of 60% per seed. Each fit sees the same pairs and layouts. Observations across seeds and opposite teaching histories are correlated. This comparison of extreme overlaps within a history cannot rule out other effects of visual similarity. The earlier picture set gave 90/90/91 complete signed and 86/86/94 GRU. All 112 earlier signed losses had a positive surviving term. On GRU the corresponding counts were 31/41, 30/42 and 29/34. The middle old control fell short of the 75% retention threshold.

This result identifies destructive addition on the observed trajectories. It cannot establish that the original contribution by itself would have driven the right later clicks after a different learning history. Simply closing the connection to new information could also disable reversal. The next comparison must check both retention and accepting a change on the model's own actions.
