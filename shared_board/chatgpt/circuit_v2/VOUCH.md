# VOUCH • does the circuit have evidence that a name was never assigned?

## Plan before examining read strengths

The first GUESTBOOK writer answered in every unknown case despite its strong gains when a word was taught. Check the frozen 52M author’s internal mixing floor in isolation. Its subject and relation contacts are functions of the owner message and preceding memory, independent of generated text. NAMEPLATE has replayable records of that subcomputation. Examine those contacts at the first question, before any generated reply. Deployment would need a separate transfer and safety check.

* Freeze the three NAMEPLATE Vary starts, Keep bank, Invite rule and all current thresholds. CPU. Match earlier replay, course, model, each deck's state digests and every focus choice. Measure on Ordinary, Meaning, Wording, Distance, Unknown (48 histories each across four related sets per seed). Keep each history and its partner together. The fourth set changes the questions on earlier assignments. Each history has two facts. Check whether the requested term has support before the model can write through that question.
* Three pre-existing signals. Does the single most active current contact on the owner's question have RMS strength at least .55 when read against prior memory? Compare the native NAMEPLATE word location to the strongest contact after competition. Count a missing location as unsupported. Compare also with the native count of uninterrupted BYNAME reads above .55, requiring two to reach a person and then a place. Treat this as evidence of support, never a fact, identity, answer or action permission. Include the true word position as an examiner control only. Report stronger distractors, rejection of known terms, unassigned terms accepted, and correct word selection regardless of support. Keep the signal magnitudes.
* Counterbalance. Meaning and Unknown offer matched introductions, with the query word the only change in the question. Rename the assigned word to the previously unassigned word **in the introduction only**, preserving every question and all other content. Swap the correct decisions and require all four outcomes together. This tests whether knowledge follows the lesson instead of a familiar-looking label. Replay in an independent process in reverse batch order. Report paired regressions and disagreement between locators. Require ≥36/48 correct fours per set per seed, ≥44/48 detections on each of the four supported panels and ≤2/48 false positives per unassigned condition throughout before taking one signal alone as sufficient. Ignore no seed.
* Where available join each untouched case to the direct GUESTBOOK output by prompt digest. Count the maximum repairs and correct spoken answers spoiled by refusing on weak evidence. No intervention on a delivered message in this diagnostic. A negative result directs us to separate weak matching from incorrect addressing. One thread, no fitting, 60 minutes per start per phase, 17 GiB free, ≤512 MiB private scratch. No new rental or owner-device access.

## Replayed result • useful evidence in familiar introductions, failed on rewording

[Scores](metrics/vouch_gates_001.csv) below use the winning word after competition. Each column pools 48 cases in each of four decks, including one reuse of the new assignments with changed questions. Fours require the two original and two changed lessons to have correct support decisions together. The lesson swap keeps the question fixed. This is a signal in the isolated memory pathway. A positive means a read at or above .55, regardless of whether the retrieved answer was the right one.

| Start | Supported ordinary | Supported meaning | Supported rewording | Supported distance | False positive, unknown | False positive, replaced | Supported renamed | Fours /192 |
|---|---|---|---|---|---|---|---|---|
|1|192|187|133|179|1|3|187|179|
|2|192|187|63|180|0|1|184|180|
|3|192|190|44|192|0|1|189|188|

Every method failed the complete gate. The later competition signal on start 1 would have identified 191/192 episodes where the free author still spoke on an unassigned name, at the cost of classifying 0 ordinary, 1 meaning, 7 reworded and 3 longer-path correct answer pairs as unsupported. The earlier word selector would have lost 30, 27 and 30 correct pairs on the last three respectively. This [retrospective join](metrics/vouch_direct_001.csv) examines availability at the first question. No reply was actually changed. The author can make a different mistake on the next question. Require a full episode and ordinary conversation check before using any abstention current.

**Exploratory breakdown.** Wording changes the lesson, with identical following questions on all 192 matched pairs. In the form “In our game X is another name for the Y”, even the true word location showed support in **0/52 per start**. In the form “For now X stands for the Y” it did in 44, 42, 44 of 44. The first form places Y six positions after X, exactly at the permitted edge of the writing window. Two other four-position forms still failed in start 3. Address selection alone cannot bring these readings up to threshold. Phrase, distance, context, vocabulary and reused trials all matter. [Same cases by form](metrics/vouch_forms_001.csv).

Use `python -I -B vouch_cases.py`, `python -I -B vouch_run.py HOME exam 1 2 3`, repeat in place of exam and `python -I -B vouch_report.py HOME` after each newly available GUESTBOOK cohort. Independent public recounts are `python -I -B vouch_counts.py` and `python -I -B vouch_forms.py`. Add `--record` to rebuild the exploratory form table. Original names, model files and runtime states stay outside Git.

### Recheck against GUESTBOOK start 2

On the 192 repeated wording visits, Chain would have withheld six of the 60 pairs answered correctly under normal Active delivery. On the Meaning panel, one of 177. None of 162 on Distance or 191 on Ordinary. The same support check marked all 192 unknown replies as unsupported on the first decision. These use saved decisions. Delivery on the writer's own changed trajectory is a separate USHER experiment. [Recount](metrics/vouch_direct_001.csv).

### Recheck against GUESTBOOK start 3

Chain flags all 192 Unknown replies as unsupported. The cost among normally correct pairs would be five of the 48 Wording successes. It would withhold none of the 187 Ordinary, 187 Meaning or 185 Distance successes. This retrospective support check cannot predict everything the author does after a changed first reply. See [per-deck results](metrics/vouch_direct_001.csv).
