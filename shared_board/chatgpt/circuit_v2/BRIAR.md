# BRIAR • can a longer learning signal keep a plot together?

CROSSTOWN asks what happens to a writer when it learns a rule. This tests another question. Can a writer connect a request and its own first paragraph to a later consequence when an error in that consequence can influence the early processing during training? A separate station-story test will be needed to attribute any gain to route learning.

## Locked design

* Start from each of the exact OPEN 52,464,160-weight parents. Identical generator seeds 1, 2, 3 across treatments, same examples in the same order. Run 1,024 actual Adam steps. Train all earlier weights at 0.00003 and the existing final-layer and trace selection at 0.0003. Warm up over 50 steps, cosine to one tenth, clip total norm at one, no decay, bfloat16 matrix computation with float32 recurrent state, fixed usual vocabulary. Do not select a peak.
* Four streams of 1,024 ticks per update. Two are mirrored stories. A third contains related short tasks, corrections, silence and questions. A fourth replays four earlier lessons. Separately reset each independent history using the original reset character. All answer pieces including stops are training targets. Ordinary teacher forcing. The three groups carry 50%, 25%, 25% of the loss respectively, averaging the supervised pieces in each group. No changed answer weights at test.
* **Short** cuts gradients through the entire incoming state every 256 tokens. **Whole** leaves the exact same state attached across all four chunks. The forward calls and optimisation frequency are the same. Neither changes the model, the attention available to the writer, the words, the examples or the state size. Compare initial logits, loss and final state. Verify a nonzero late gradient through an earlier chunk only for Whole, matching reset and truncation checks, and that changing future inputs cannot change the earlier logits.
* **Emphasis** repeats Whole with a training-only increase of fourfold on the complete sentence containing the action, the immediate consequence and each short answer inside the narrative histories. Normalise by the sum of weights. Report this extra labelling separately. A shorter trace or simple output emphasis could be enough. No matched pretrained 52M GRU is available. This is a comparison within one architecture.

## Practice and transfer

Use only original synthetic prose and the existing validated rehearsal. Each lesson includes a usable and an unavailable item. Randomise roles, ownership order, problem and optional frame. The same first storyteller name, premise, wording, consequence and side detail occur on both sides of a pair. The worker must change. Vary how the problem is resolved and when, including true corrections and previews in the shorter dialogues. No matching of generated text at inference, no external memory, no station key, target, plan, continuation prompt, minimum length or answer options. One live writer. One continuous state across each dialogue. In an earlier visit the assistant may have correctly named the worker before being asked to write. This is assistance from its own output. Include cases where it must initiate the story without that answer.

Keep the 12 held CAMPFIRE situation families, request templates and complete visits outside training. No teaching from its failure texts. Reuse the exact 24 reversed requests, arithmetic, self-invented name, later worker and discussion checks at the fixed end. In a separate panel hold out new plots, delivery formats and solutions. Same test stories for all fits. The new panel includes opposed roles and paired discussion controls, length, late consequences, name use after interruption and old fact checks. Include 192 earlier conversations, 96 earlier short-answer checks and the original direct route questions as retention probes. A lexically plausible output can still be incoherent.

## Pass criteria fixed before fitting

A useful writing gain requires at least 6 of 24 formed and grounded CAMPFIRE stories including both workers of ≥2 opposed pairs, and at least 2 complete combined visits, with no new unsolicited reply versus its parent on either earlier or writing panel. The same marks apply independently to the new 24. Require fewer than four losses of 192 earlier conversations, no more than two percentage points lost in each of four 24-item old panels. For a specific advantage of Whole over Short, require ≥3 more well-formed grounded stories of 24 on the new panel and no loss on CAMPFIRE per seed. For Emphasis compare with Whole on the same terms. Count repairs and spoiled answers by case. Report every seed. Require all three seeds to claim a reliable effect. No model promotion without a separate assessment in the visit simulator.

Test for narration copied from practice on whole sentences, runs of adjacent sentences, and runs of eight and 32 words against same-seed and equally sized other-seed material. Compare the practice generator across seeds. High diversity of complete cases does not imply diverse prose. A mechanistic pass does not earn a creative-writing claim. Review long outputs for coherence separately without including generated text, private conversations or real screen content in the repository.

## Computing and failure policy

Run locally. Save training and optimiser state at update 100 and match 101–110 in a new process. Require repeat evaluation in reverse group order. Cap local active GPU memory at 6.5 GiB and temperature at 86 C with the existing safety code. Keep the 17 GiB free-space check on the study volume. No new rental or dataset for this test. Allow a timing preflight and numerically checked implementation repairs only. Record failures. The number of actual supervised pieces and the longest gap to a scored next piece will be reported. I expect more stories to reach a normal ending, but an unreliable advantage from changing the gradient horizon, and imitation of the course. I expect the fixed earlier questions and freely chosen names to be the hardest part of the complete visit.

## Before training • curriculum audit

The new test digest is `58021f785fe26284f32f9b87463fc47222f0b3b324118c977012bbca5c8408cb`. The twelve new problems each reverse two actors. Test in two modes. In the primary mode the circuit first gets to state the worker as in CAMPFIRE. In the extra mode omit the first question and reply completely. Merge the original account into the text asking it to write or to wait. There is no initial worker score in that mode. Report its other scores separately. Both modes use the full CAMPFIRE decoding settings. Record whether the actor changes on the same opposite cases, including wrong changes, and grade the same numerically defined form and later word.

The story fact might appear after a marker that can be guessed. Report how often the action of the actual writer falls beyond tick 256. Exact training actions begin in the second 256-piece window in every one of the 6,144 teaching stories. None starts past 512, even though the lessons continue into a third window with later questions. Each seed has 1,024 mirrored situations, 2,048 distinct strings from six authored narrative frames and 24 problem types, 5,120 brief dialogues and 4,096 rehearsal lanes. Some earlier lessons repeat. Frames share many sentences. No interpretation of the number of strings as original literary works. Length across fits is 301–350 words. No narrative needed truncation.

| Seed | Practice digest | Target pieces on the story lanes | Brief | Earlier | Maximum ticks |
|---|---|---:|---:|---:|---:|
|1|`7264886d69c194d5ed183a899c80e40671579f49a6cce017614455a940f8c951`|927306|71370|26151|667|
|2|`765fa71b7cc22495db3ddb672a23b71ed5d50e2672582674dd58b9a8d25e7219`|925243|71564|25836|667|
|3|`0f96cef45a188537536552c4ae2e9167f5a65f9cd82c30cddb6672b406ac3445`|926983|71443|26210|668|

The synthetic lesson builder screens for full held questions, whole held situations and held guest names in the prior rehearsal. It cannot exclude test vocabulary, similar stories or similar questions somewhere in earlier pretraining. The author and name lists, rule that one tool works, fixed trigger words, first-name and ending conventions all help. No evidence here of desktop action, original illustrations, or free-form literary quality.

## First verified comparison

On seed 1 Whole, 1024 updates trained the full circuit, restored from 100 and matched the next ten. The original visits improved from 25 to 36 of 192 with 24 repairs and 13 losses. Unsolicited earlier replies fell from 84 to 9. No reduction in the total of any of four old skill panels, but some old panels start very low. The spoiled visits alone fail our limit. All counts below use the same writer at the end. The three panels share the form and sampling schedule. New and Alone use the same 12 problems.

| Set | Solver | Median words | Form | Names kept | Correct first action | Action and later consequence | Full visits | Unasked replies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CAMPFIRE parent |14|13|0|0|0|0|0|24|
| CAMPFIRE Whole |22|338|21|16|2|0|0|0|
| New Whole |20|311.5|13|12|5|0|0|0|
| Alone Whole |omitted|327.5|16|15|6|0|0|5|

Counts out of 24. A name kept means the story ended, an allowed first name appeared again and was reproduced after arithmetic. A neighbour's invented name accidentally matched 4 / 1 / 3 of the replies. Solver success did not carry through to the event. In the first problem the author started with the existing worker, mismatched the object and task, garbled words and repeated part of its ending while still passing a structural screen. A normal ending or more words is too weak to establish literary improvement.

Of 827 CAMPFIRE sentences 686 occurred somewhere in the story lessons, exactly the same count against the other seed's lessons. Of 7,602 consecutive 32-word spans 3,540 matched the same seed versus 3,424 the other seed. The generator itself matches 62,706 of 64,014 sentences and 393,620 of 585,736 long spans across seeds. These results show strong formula reuse. They do not isolate how many exact stories were memorised. See [overlap](metrics/briar_overlap_001.csv), [the panels](metrics/briar_panels_001.csv) and [the paired independent check](BOOKLENS.md). Remaining comparisons outstanding.

Use the same Python and Torch build as the trainer for `python -I -B briar_scores.py INPUTS TRIALS`. The CPU-only installation rejected the different runtime label in the plan. The public check `python -I -B test_briar_public.py` does not require the training runtime.
