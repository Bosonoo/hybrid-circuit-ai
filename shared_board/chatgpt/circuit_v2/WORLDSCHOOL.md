# WORLDSCHOOL • does a broader education help a fixed 52M circuit?

Plan frozen 2026-12-24 14:21:43 UTC. No structural change. The side review reports about 84% single-sentence overlap even **between two practice decks**. Test that with [CROSSDECK](CROSSDECK.md). In [SHIPYARD](SHIPYARD.md), a separate assisted writer can give a short job answer and then choose a different worker in its own story. More repetitions of either task alone may be cheap. Could a broader range of experiences help when the same model must keep connecting them? This is the first stage of an education study, aimed at useful transfer with no new weights in the architecture.

## Starting point and budget

Start independently from all three signed-off [OPEN](SEAFOLD.md) language writers. Preserve the 52,464,160 coefficients, 28,197 recurrent values per stream, including 6,144 RIVET conductances, 4,096-piece tokenizer and speaker boundary. For this first comparison train the same 4,524,288 coefficients as SEAFOLD, the existing goal current, own-writing trace and final cascade layer. All other connections and activation rules are identical. No new memory head, ranker, external answer selection, test-time template, reason flag, tags from the generator, replay of the request or teaching signal during evaluation. Only the visible turns as token pieces, its own emitted pieces and its recurrent state. Training labels are the desired turns, including end and quiet. A teacher can show a short public explanation or a story in practice. Do not require an emitted working trace at test. No motor, UI or autonomous desktop claim from direct text. No larger model or release.

Run the first stage locally. No new charges authorised by the study. Stable free memory and ≥17 GiB disk throughout. On the first local GPU check, three steps and a two-step restart plus generation on the old 224-position course in 256 positions took 17.44 s after loading the interpreter. First update 2.503 s. Further steps 1.095, 1.130, 1.284 and 1.218 s. Peak 2,544,006,144 allocated bytes. The full experiment has its own ten-update restart test. A prior check used a CPU build and could only verify the three parent hashes, not CUDA. No weights kept from the timing fit. See `worldschool_clock.py`. Keep local measurements separate from any later rental decision. No new source downloads. No personal inputs, system access or externally sent text.

## Matched practice

1,000 updates × 12 histories × 256 positions, split into ten blocks of 100. Three independent writer parents and lesson seeds 1, 2, 3. Use the identical optimiser, masks, 256-slot horizon, supervision schedule and row count throughout. Each history starts with one reset and contains all turns without a reset. Trailing padding starts no new task. No dialogue or answer can be clipped to fit. Use Adam, rate 0.0003 with linear 24-update ramp and cosine decay to a tenth at 1,000, clip 1. Mean cross entropy over reply pieces in each row then equal mean over rows. Re-evaluate 10 updates after step 100 with fresh optimiser restoration. Save checkpoints at 100, 300 and 1,000. Keep the first and last answers and costs, compare learning at equal checkpoints. Decisions use only 1,000. A data, leakage, cost, thermal or repeatability failure pauses the affected route. No authority to silently shrink the test. All earlier variants and incomplete runs stay in the record.

Use six pairs per update. Five variable subject pairs and one earlier-skills pair shared by all arms. In each pair the examiner varies one consequential fact. Keep the exact counts of independent histories, learning steps, supplied speaker turns, actual input pieces and target pieces including end across the three variable curricula per subject and 100-update block. Select whole examples with a deterministic count balancer before fitting. Identity of every hidden situation, realised prompt, answer string, domain, mechanism and course is hashed separately. Report selection effects and actual counts. Equal numbers of token positions alone would be insufficient. Clause order, vocabulary, meaning and structural diversity are all part of the wider course. No causal attribution to exactly one of them.

* **Repeat** takes the first block of the narrower syllabus ten times with deterministic order changes. Its higher number of repetitions per episode is intentional.
* **Many** starts with precisely that first block and uses ten distinct blocks from the same generators. Same training compute. This tests more variation within the familiar course. The original approved parent before further training is also evaluated. The earlier FORESHADOW results are separate historical context.
* **Varied** uses ten blocks with a broader range of causes, constraints, event structures, voice and questions. Changing mappings between episodes prevents a fixed answer from working. Keep the same families of final actions and answers. Match earlier-skill examples exactly to Repeat and Many.

The initial goal is a tenfold increase in distinct **variable** training visits over repetition, measured after selection. Do not call ten times as many pieces ten times as many independently different problems. Quantify held verbs, answer reuse, distinct rule maps, world states and reversal pairs. Defer a 100-fold comparison until this first transfer and learning curve are known.

### Lessons

* People, equipment and consequences. A question about the responsible worker, a brief conversation, a story on request, then a follow-up about a name chosen by the author. Use the earlier disjoint person-by-tool training combinations, including the FORESHADOW generator in the narrow control. The wide arm adds other reasons to act, writing styles and causal links.
* Position and time. Track possession, a moved container and where its contents end up. Reverse transfer and mention order separately. Include counterfactual and irrelevant events. A later question or action must use the resulting state.
* Locally taught meanings. Change the rule across histories. Ask about both the demonstrated response and a consequence. Move between demonstration, another topic and an application. Do not reveal the test action in the subsequent question.
* Commitments and interruptions. Keep fiction, possible plans, confirmed corrections, names, refusal and cancellation distinct. Answer the unrelated question. Resume only the still valid task.
* Connected decisions. Make a short practical choice from evidence, explain a verifiable link, retain the goal across a change and give the consequence. Balance the order of causes and alternatives. Include different settings, causal chains and short dialogue. No action beyond the synthetic answers in these lessons.
* Preserve earlier arithmetic, ordinary language, explicit silence and self-referential replies. Check retention both within the training distribution and on the previous independent battery.

## Test boundary

Use existing 12 familiar and 12 reworded study cases in each of four crossed assignments, including the earlier 48 interrupted jobs → greeting → original prose → name visits. Require the last reply to use the name chosen in the writer's own story. Record uncompleted, repeated and stopped answers without cutting them to size. Keep the previous 96 retention questions and all paired histories. The old screens are known comparisons. Freeze 24 additional paired histories per subject and horizon with three forms (unseen assignments, held expression and longer intervention) before fitting. Hold complete scenarios together. Keep an unseen scenario and question family outside practice for each subject. Include longer pauses or additional events without telling the model the correct result. Report both individual outputs and cases where the two opposed histories were both answered correctly. First failure, off-target speech on cancelled instructions, and later correct actions all count separately. Generation must use only its own trajectory, shared random tapes, no injected worker or earlier answer and no answer-aware stopping. Freeze further scoring details in a companion test note before fitting.

Demand **at least 10 percentage points more complete opposing pairs on the new reasoning histories** than both Repeat and Many in every seed, at least four more delayed whole events of 48 stories on every seed, at least two more delayed complete visits on each seed, no loss over two points on any earlier measured skill and no increase in prohibited responses. Compare Many to Repeat separately using the same criteria. Also compare to the unmodified source. Fixed common reference and equally sized practice samples for repetition. More fluency or fewer reused sentences alone cannot pass. A task-specific gain warrants a focused diagnosis. Earlier V2.5, visual and safety gates still apply. Evaluate full visits in the simulator only after the language results warrant that expense. No conclusion of creativity without masked independent reading.

I predict a wider course will improve the **new** questions in at least two parents but will struggle on unfamiliar long chains and may hurt the earlier specialised stories. I doubt a clean all-seed gate. The narrowly varied arm may be stronger on repeated wording. A source producing fluent prose with no correct transfer counts against the recipe.

## Later branches, excluded here

Keep verifiable intermediate conclusions, short worked explanations, fixed hidden passes and learned extra passes as separate controlled comparisons against answer-only learning. Measure useful outcomes after removing any extra supervision. Proposed public reasoning and dialogue sources remain candidates pending owner approval, source terms, duplication, safety checks and separation from held cases. No external teacher is used in this first comparison.

## Before first fit

The fixed [exam and balancing protocol](WORLDSCHOOL_EXAM.md) checks 864 histories plus 96 older controls. The three first courses each use 1,344,684 nonpadding pieces, including resets, and 365,824 labelled targets. [QUICKSTEP](QUICKSTEP.md) qualified on exact replays. No inclusion of the newly authorised external data in these controls.

## First matched local timing and exam • 24 December UTC

Use `worldschool_clock.py ROOT 12` for the initial hardware check and `quickstep_check.py ROOT` for the faster recurrence test on the private approved parents. Run `worldschool_balance.py ROOT i` once for each seed i in 1, 2, 3. Keep the generated 12 × 256 chunks outside Git. Inspect `worldschool_cases.py ROOT` before any fit. Example commands for one seed, with separate processes for replay.

```
python -I -B worldschool_cohort.py ROOT pre 1/repeat/learn 1/many/learn 1/varied/learn
python -I -B worldschool_cohort.py ROOT fit 1/repeat/learn 1/many/learn 1/varied/learn
python -I -B worldschool_cohort.py ROOT exam 1/parent/first 1/repeat/all 1/many/all 1/varied/all
python -I -B worldschool_cohort.py ROOT repeat 1/parent/first 1/repeat/all 1/many/all 1/varied/all
```

Each cohort can be divided into separate invocations. The actual first fit was Repeat, seed one. QUICKSTEP preserves the float32 multiply and add separately in each recurrence and distributes independent lanes across threads. The speed check verified outputs, all derivatives, and each of three consecutive training updates. The full course additionally requires the ten-update independent restart. Per seed, Repeat, Many and Varied each have 1,344,684 / 1,344,575 / 1,344,594 input positions and 365,824 / 365,625 / 365,832 targets. Counts also agree by subject and 100-update block. No single run uses all three schedules.

**Seed one Repeat vs initial OPEN.** In the 48 interrupted visits the correct occupation came back 12→23 times. The intended worker then appeared in 3→21 stories, the correct object in 13→6, the writer's name was recovered 4→22 times and the greeting 0→48. Zero complete events and zero complete visits at both points. Correct opposing pairs on the four other subjects 0→8/288. A familiar style is readily learned. Of 398 sentences in the repeated study, 215 matched this seed's reference deck and 224 the neighbouring one. Whole-story matches 0. Keep the cross-deck control in view. This is an incomplete education comparison.

[Public measurements](metrics/education_panels_001.csv) include older and held results with separate step counts. Use `education_scores.py` and `education_prose.py` in that order on a private reproduction, then `test_education_public.py`. Public checks do not require the source language data. “Own” and “next” in the prose measurements refer to fixed 3,584-story FORESHADOW reference sets. “Repeat”, “many” and “varied” refer to exactly 2,000 training responses per seed, reconstructed from the supervised token lanes with the original paired hashes.

## First two complete 1,000-update comparisons • 2026-12-24 19:24:17 UTC

Each 52M writer was asked for short answers and an interrupted story in the legacy evaluation. The other decks ask for ordinary conversation and more ambitious stories. Each result below has a second evaluation in reverse order. Counts show **seed 1 / seed 2**, never pooling branches as independent examples. The masked readings stay closed until all three sets are marked.

| Outcome | Initial | Repeat | Many | Varied |
|---|---:|---:|---:|---:|
| Both answers right on opposing non-story trials /288 | 0 / 0 | 8 / 8 | 10 / 11 | 32 / 24 |
| Job reply /48 | 12 / 2 | 23 / 18 | 25 / 18 | 18 / 14 |
| Right worker in story /48 | 3 / 4 | 21 / 19 | 19 / 19 | 15 / 18 |
| Right tool /48 | 13 / 6 | 6 / 10 | 9 / 9 | 9 / 7 |
| Name returned later /48 | 4 / 39 | 22 / 35 | 1 / 36 | 7 / 21 |
| Story event /48 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Complete ordinary visits /192 | 25 / 17 | 15 / 22 | 13 / 20 | 12 / 22 |
| Final ordinary turns right /192 | 29 / 51 | 18 / 53 | 16 / 48 | 19 / 48 |
| Unwanted ordinary replies /84 | 84 / 84 | 16 / 0 | 18 / 0 | 23 / 0 |

Of the two Varied totals of 32 and 24, **26 and 23** are pairs about what the person intends. The rest are verb pairs. This gives an example of a real effect limited to a small part of the course. The occupation answer is a poor shortcut for deciding whether the writer will assign the right worker, item and action together. A prompt teaching the form of a greeting was much easier. All six new fits returned 48/48 after starting at zero on both parents. On [CAMPFIRE](CAMPFIRE.md) no fit among these six achieved a long story or a complete writing and discussion pair in 24 tries. Varied in seed 2 made two unsolicited starts there despite zero in the ordinary quiet test. A refusal score cannot transfer between the two tests by assumption. No three-seed decision yet.
