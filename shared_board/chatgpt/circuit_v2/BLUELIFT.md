# BLUELIFT • change one thing at the first plateau

Frozen 2026-12-24 17:51:11 UTC, after the first BLUELEAF instruction stop and before the ROOTPRESS gradient study or any revised training. The first writer got better at text prediction after 19,000 updates and at remembering the name used in a short interrupted story. Calls for ordinary answers went worse and the requested whole events were still missing. [READMETER](READMETER.md) shows no broad reversal at the start of a reply. We should first distinguish slowing the update from direct competition with the repeated practice.

## Decision and controlled comparison

1. Freeze the original [BLUELEAF](BLUELEAF_TEACH.md) fits for each seed when the first three consecutive blocks fail the 0.2% improvement rule. A fit reaching the actual end first stays an end, with no branch on that file. Run [ROOTPRESS](ROOTPRESS.md) on each qualifying instruction fit before fitting its revision. Choose one change for all eligible seeds using seed 1 only. If its predeclared substantial opposition flag is set, halve the rehearsal fraction from 25% to 12.5%, conserving total loss weight, and leave the learning rate unchanged. Otherwise keep rehearsal at 25% and restore the original peak rate of 0.00005 as a **constant**. No new parameters, data, supervision or scope. The first comparison is development informed. The later seeds confirm it.
2. Fork immediately **before** the three underperforming blocks. Step 16,000 on seed 1. Use all the original parameters, carry, exact stream positions and Adam moments. Replay those same three blocks for training under the selected single change. The original fit is the control on those windows. Require the exact same source and rehearsal selection, numbers of labels and active steps. Check one normal update for parity on a disposable state. Check the first ten revised updates against a restart from a second process, comparing losses, gradients' norms, model, carry and optimiser hashes. Re-enter from the last verified revised block if interrupted. Do not append to the original history. Report overlapping compute. Count unique consumed training records only once per seed.
3. Set the new consecutive-failure count to zero at the fork with the original best loss. Keep every other stop rule including the 0.2% minimum and three consecutive blocks. Retain scores after every 1,000 actual updates and on any shorter final block. Stop again on three failures. No extra chance, alternative revision, new checkpoints cherry-picked from a curve or source reopening within this test. Never declare an incomplete file complete.
4. At the original stopping point compare the branches. Require ≥0.2% lower guided loss versus the control, ≥10 more exact ordinary **final** answers on 192 visits and no more unwanted replies, with ≤2 points lost on each old skill relative to the control. Report scope and every seed even if this test fails. Also score the last revised checkpoint if later. Apply the original deployment criteria independently versus the original parent. A better step size on only next-piece loss cannot establish transfer. Report losses and each autonomous test including cancellations, complete delayed events and interrupted visits. Both exams must replay in reverse order. Sealed cases remain untouched. No live devices or rentals.
5. Prediction. Expect no substantial opposition on seed 1 and a larger parameter displacement at the old rate peak. I doubt that this alone will reverse the missing connections across complete events, or restore ordinary answers and meet the promotion gate on all seeds. A second stop or regression will rule out simply continuing under that setting. Consider a new study of the still-unused material only after inspecting the actual measurements. Never use a development answer as a lesson or reduce the test requirements.

## Commands

First complete the two ROOTPRESS replays. For an eligible seed use `python -I -B -u bluelift_run.py CACHE HOME 1 pre`, then `python -I -B -u bluelift_run.py CACHE HOME 1 block 3`. Additional blocks use `block 30` under the same stop checks. Use `python -I -B bluelift_read.py HOME 1 19000 exam` and `repeat` in separate processes, replacing 19000 by the registered comparison or endpoint. The same local source, temperature stops and 17 GiB free disk floor apply. Keep all original checkpoints and every revised endpoint outside Git.

## Matched course checkpoint • 2026-12-24 20:19:41 UTC

First seed. The training reader resumed the step 16,000 state and matched ten updates across processes. The three new guided losses were 2.825923, 2.818346 and 2.811838 against 2.827444, 2.822892 and 2.819349 for the original 17,000 / 18,000 / 19,000 steps. Both had reached 64,292 complete training records out of the eligible 96,803 at step 19,000. Relative to the original, this is a 0.266% reduction in next-piece negative log likelihood. It meets the guided comparison alone. The second and third blocks each clear the consecutive-failure threshold and the variant can keep training. This is a provisional training measurement. Count course completion, unaided answers and all independent replays separately below.

## First complete instruction course • 2026-12-24 21:02:16 UTC

Seed 1 reached 28,673 windows, **28,671 actual updates** and 96,803/96,803 eligible visits. Two windows had no targets. The terminal receipt has a complete-history marker, and ten resumed updates agree byte for byte with the earlier trial. The original branch stopped at 19,000, the revised branch took over from 16,000. Count the overlapping 3,000 updates in the compute record only. The end is 9,671 updates beyond the old stop. The instruction source was filtered, and this accounts for neither the entire unfiltered release nor any of the separate [chat course](BLUECHAT.md). Seed 1 is the development case for this choice of rate.

On the same independent instruction sample with a supplied prefix, mean negative log likelihood changed from 3.372211 to 2.751414, a reduction of 18.41%. Against the earlier 19,000-update stop it fell by 2.41% over the extra lessons. Only the two step-19,000 writers match in exposure. The guided improvement continued gradually. Keep the [small experiment in delayed transfer](GROVER.md) separate. Claims about ability to answer depend on free generation and the second replay of each evaluation.

## What the writer actually said • 2026-12-24 21:20:05 UTC

Seed 1 only. Both the 19,000 and 28,671 checkpoints now have matching forward and reversed evaluations, the same writer across the ordinary conversation, reasoning and [long story](CAMPFIRE.md) tests. At 19,000 the restored rate added only **one net correct final reply** (9→10, needs 10 additional successes), gave one extra unwanted reply (18→19) and lost ten of 48 delayed names. The prediction-loss improvement alone clears its own threshold. **Fail the matched comparison.** Longer exposure is a separate question.

| Unaided answer | Before | Original 19,000 | Revised 19,000 | Revised end |
|---|---:|---:|---:|---:|
| Words required, exactly right /300 |86|71|73|75|
| Correct silence /84 |0|66|65|65|
| Final reply /192 |29|9|10|9|
| Whole visits /192 |25|7|7|6|
| Both complete opposing visits /96 |5|0|0|0|
| New non-story opposite pairs /288 |0|30|29|37|
| Job on the interrupted story /48 |12|23|25|23|
| Name used in its story, recalled /48 |4|32|22|32|
| Interrupted story structure /48 |19|44|45|47|
| Required event /48 |0|0|2|0|
| Whole interrupted visit /48 |0|0|1|0|
| Change, Remember, Stop, Talk /24 each |21,23,0,0|20,24,24,4|20,24,24,4|21,24,24,4|
| Median length of longer prose, words |13|65|21.5|31|
| Maximum length, words |29|160|236|951|
| Whole story and discussion /24 |0|0|0|0|

The final writer had two long responses and one passing the form check. None met the cause check. A single 951-word response shows why selecting only the longest output would mislead. Keeping a name and writing complete sentences can improve while relationships disappear. Of the 37 new paired successes, 31 are intent, two parcel, one supply and three verbs. None is on the longer conditions. The continued training also recovered one old change response. **No promotion.** The [next source](BLUECHAT.md) continues from the actual last instruction state, including its weaknesses. No access to earlier answers at test.
