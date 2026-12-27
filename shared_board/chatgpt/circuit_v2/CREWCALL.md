# CREWCALL • can a short answer and an action come to agree?

Frozen 2026-12-24 20:30:06 UTC after checking the generator and before any learning or pilot. On the [marked simulator](SHIPLOG.md) answering the occupation question did not guarantee the right person used the object. [GROVER](GROVER.md) showed delayed generalisation on a small, fixed circular table. Before committing to longer training in the writer, test whether that phenomenon reaches a distinctly different task. This is a small controlled study with no pretrained text, pages, supplied item class, planner or software action. It is **not** a retest of actual prose.

## Six observed symbols to a freely emitted answer

Two people have different instruments. Ask which could produce a desired effect or ask for the event. For instance, the contacts `Ari bell Bev lamp sound who` require `Ari .` and the same prefix ending in `scene` requires `Ari rings bell .`. Switch the instruments without changing the people. Or reverse their order. Or request light instead. The assignment, mention order, desired effect and question are four independent two-way choices, yielding sixteen related replies per group. Never present the short answer before generating the event. The first five observations are identical for the two questions. Every one of the 33 possible outputs remains legal throughout. Score the first model stop, or fail after four pieces. With a tie within 0.000001 fail the affected response. The unique nine actions are conventional labels, including combined forms like `writes_with`. Only the words at the six positions are observed. The hand-built vocabulary, contact boundaries, fixed positions, maximum length and paired assignments are substantial help. No learned recognition of a printed instruction or natural-language generation is being assessed.

Generator seed 938104, decks pinned by `crewcall_cases.EXPECTED`. Nine people, nine instruments in three hidden groups, three outcomes. Each person practises six of the nine individual attachments. Put all orders and questions of one group in the same deck. Train on 18 groups (288 replies). Monitor 9 new combinations of the same attachments and teams. At the end use 27 groups made entirely of unseen person–instrument attachments, plus 27 across different teams using familiar attachments (432 replies each). No overlap in full prompts. Multiple rows within a group reuse the same facts. A rival control changes the desired effect to its opposite in the **answers** of half of training groups only. Every question still has exactly one answer, and this preserves the whole answer histogram. No scrambled assessment keys.

## Learning, control and decision

* Identical initial weights within model and seed. Same two 32-wide electrical Contacts layers and 64-wide GRU with 32-wide output projection as GROVER. Replace the alphabet with 33 tied trainable codes in both. Expose every parameter. One active state for the entire account and response, reset only between independent examples. Three seeds 1–3 each for electrical and GRU with AdamW decay 0 and 0.2. Add the inconsistent electrical condition with decay 0.2. Full batch, 32,000 updates, rate .003 and clip 1. Teacher-forced mean next-piece loss over the response including its stop, 864 labels per update. At test feed back the model's own words. During scoring there is no earlier answer from an examiner. Verify split and whole prefix give matching logits to 0.00001 and interventions on training-only target tensors cannot change autonomous predictions.
* Run locally, one CPU thread per process, no rental. First time 100+10 updates on a disposable copy. Measure training, ten-step repeat, held examinations and elapsed separately. If projection exceeds 120 minutes per fit or free disk drops below 17 GiB, pause and inspect execution. Save at update 100 and the seven positions in the script. Require an exact fresh process replay of the next ten gradients, losses and updated parameter and optimiser receipts. Regenerate both unseen sets, in reverse order in a third process. Capture four emitted choices and tie flags, including misses. Do not select an intermediate checkpoint. Stop a failed execution for diagnosis. No change in duration in response to a partial score.
* Every 100 steps including zero, count full-sequence responses from the learner's own inputs. Log practice minimum using full teacher-prefix exactness between samples, a separate diagnostic. Mastery begins at three samples of ≥286/288 in a row. A delayed transition requires all first three to be ≤72/144 on the monitor, then ≥1,000 updates later three consecutive samples of ≥130/144 with practice mastery, and meeting both high thresholds at the final three samples. Record practice losses after mastery. Also report terminal transfer even if no delay. For each held deck require ≥90% full responses, ≥90% of scenes, ≥90% where **both** prompts are correct on the same facts, and ≥70% of whole groups with all sixteen right. Require the above marks on both decks and all seeds for an affirmative result. A decay effect needs at least a 20 point full-response advantage over zero decay on each seed and deck. Also require this margin over inconsistent examples for the electrical learner. No claim of a fundamental circuit advantage from one layout.
* Count who correct but wrong scene, scene correct but wrong who, right worker with wrong action or object, right action and item with wrong person, same answer after a change, and the end signal. Compare the item and actor roles separately. Expect short answers to improve first and scenes to lag. I doubt that all three electrical fits will clear the intact-group and delayed-transition tests. A failure to generalise here will weaken the case for treating more repetition as a solution to story errors.

Use `python -I -B crewcall_run.py HOME pilot 1/rc` then `fit`, `exam` and `repeat` separately, substituting each arm and seed. Keep all checkpoints and output tensors private. Verify the published anonymous codes via `python -I -B test_crewcall_public.py`.

## Timed checks • 2026-12-24 20:40:43 UTC

The first 110 training steps and two sampling checks took 5.31 seconds on the local electrical run and 2.96 on the GRU. The buffered projections are 2,052 and 1,195 seconds per full fit, respectively. Both seed-1 trials had zero split-prefix logit gap. Step 100 gave 213/288 and 141/288 practice, 72/144 and 68/144 monitoring. Exact comparisons wait for the independent runs. The electrical learner has 21,664 coefficients and 128 carried values, the GRU 21,920 and 64. The models are close in coefficient count but differ in state size and cost. The pilot is disposable. Each actual run starts over.

## First electrical fit • 2026-12-24 21:06:28 UTC

Step 200 began the first stretch of practice mastery. At 32,000 it answered all 288 practice and 85 of 144 monitored prompts. It never achieved the delayed transfer requirement. Both independent exams confirmed the following counts. All 432 replies in each held set stopped normally.

| Held set | Person /216 | Event /216 | Both /216 | Action and object /216 | Complete groups /27 |
|---|---:|---:|---:|---:|---:|
| New person–instrument attachments | 164 | 118 | 114 | 139 | 7 |
| New teams with familiar attachments | 97 | 93 | 90 | 204 | 0 |

In 111 of 216 new-team cases the action and object were right with the wrong actor. Only seven answers changed identity between the short answer and the event on the same facts. A consistent error can survive both questions. The training cases are short synthetic phrases and this first result remains separate from the 52M writer. No exposure increase or test relaxation.

## First GRU comparator • 2026-12-24 21:37:02 UTC

The GRU also finished at 288/288 practice on seed 1. On the held attachments it got 164 / 121 / 120 for the person, event and both of 216 each, with 150 correct action and item and 2/27 complete groups. Across unfamiliar teams the same counts were 119 / 118 / 118, 203 and 0/27. On both models the action and item were often available while choosing who did it failed. No group advantage follows from a single start.

## All fits verified • 26 December 2026

All 15 fits practised to 288/288 including the shuffled control. No fit earned delayed generalisation or transfer under the fixed marks. With new combinations of people, the electrical learner got the action and object right with the wrong actor on 111/111/104 of 216 cases per seed. Both the short answer and the event were correct in 90/95/98, against 118/127/122 for the matching GRU. On the held attachments the ordering reversed, 114/140/119 versus 120/60/64. No general advantage.

Both [the raw practice checks](metrics/crewcall_results_001.csv) and [the held answers](metrics/crewcall_panels_001.csv) have independent repeat exams. Slashes separate seeds. Each case has two different questions. For the last two columns, “wrong actor” requires the right action and item, and a complete group requires all 16 answers. The shuffled control is shown separately.

|Variant|Monitor /144|New attachments, who /216|Event /216|Both /216|New teams, both /216|New teams, wrong actor /216|Teams complete /27|
|---|---|---|---|---|---|---|---|
|rc|85 / 87 / 82|164 / 170 / 173|118 / 141 / 121|114 / 140 / 119|90 / 95 / 98|111 / 111 / 104|0 / 0 / 0|
|raw|88 / 98 / 88|92 / 127 / 99|44 / 76 / 50|37 / 71 / 47|72 / 84 / 89|111 / 93 / 113|0 / 0 / 0|
|shuffled|28 / 44 / 38|65 / 69 / 74|5 / 2 / 10|4 / 2 / 9|22 / 23 / 29|22 / 42 / 36|0 / 0 / 0|
|gru|84 / 97 / 115|164 / 160 / 127|121 / 61 / 65|120 / 60 / 64|118 / 127 / 122|85 / 56 / 80|0 / 0 / 1|
|plain|88 / 76 / 78|63 / 63 / 38|30 / 13 / 4|29 / 11 / 4|73 / 61 / 74|96 / 95 / 89|0 / 0 / 0|

The delayed transition from the station study did not carry over. This matters for story transfer. Learning the instrument and the appropriate physical action left open the question of which person should use it. Prolonged fitting of this small fixed course did not resolve that problem.
