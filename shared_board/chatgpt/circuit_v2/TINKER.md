# TINKER • change the tool without changing the problem

[THIMBLE](metrics/thimble_001.csv) showed a way to get all 6,144 practice associations right on BRIAR without using the explicit tool relation. Learn a second use for the same scene. Keep the writer an ordinary conversational circuit.

## Locked design

Seed 1, 2, 3 OPEN. Two arms at 52,464,160 trainable parameters each. Same 28,197 live values and one unbroken state per dialogue. Use BRIAR Whole training and all its checks. 1,024 Adam steps, four 1,024-piece streams. Two mirrored worker visits, shorter lessons and old skill review. Whole gradient through the entire story, weights .50 / .25 / .25, rates 0.00003 and 0.0003 on the original groups, 50-step warm-up then cosine to 10%, no decay, global clip 1. Both arms share actor choices, teaching style, problem order, outcomes, prose and negative examples. Match seen tool counts and describe actual supervised token counts. No pretrained GRU of this size available. Do not promote an arm over a smaller control from a different course.

* Fixed always pairs a scene with the same working tool. Rotate between two broken alternatives.
* Varied also rotates between two equally plausible working tools and their particular uses. Keep the broken alternative independent of this rotation within a scene. Four families each have four tasks and four tools. Every tool can work, and every tool can fail. Mirror each worker assignment. Mix ordinary questions, actual and hypothetical changes, silence and collaborative writing. No separate gate or factual hint.
* For each family, task j trains with tool j or, in Varied, sometimes j+1 (modulo four). Tools j+2 and j+3 are only broken in that setting. In the main exam let either now work while the other is broken. Each has been seen working elsewhere. Hold out the entire combination. A visible assertion is the only way to know who and what can help. Include a familiar-task control with new requests. Retain the original CAMPFIRE, new BRIAR and earlier language exams. Each phase uses the same fixed final weights.
* In the primary set there are 12 tasks, two opposing worker choices and two opposing tools per task. Start with the writing request without an earlier answer. Reuse fixed generation keys. Compare the corresponding short answers separately in fresh histories, not as hints. Require at least 12 of 48 stories that meet the old form mark, use the correct worker and working tool rather than the rival, and deliver the required consequence in order. At least two tasks must pass with all four assignments. Also check a tool-specific physical action marker. A specific action gain requires that marker in at least half of the otherwise successful cases. Include two complete discussion and writing visits per 24, no added unwanted replies, ≤3 losses on 192 ordinary histories, ≤2 percentage points lost on each prior skill. Report story form, worker, tool, action, outcome, short answers, discussion, own name and whole visit separately. A transfer preference for Varied requires a gain of ≥6 grounded, formed visits out of 48 and ≥1 quartet each seed, retention and no excess unsolicited replies. Each older writing gate stands. Report new scenarios and wording separately. No claims about authentic creative quality from these markers alone.

I predict that the greater variety will improve short item identification on the opposed tests. I expect many familiar sentences in stories and few complete quartets. The extra positive examples might merely increase the number of competing possible instruments. Reporting the wrong tool from an earlier assignment should make that visible.

Local first. Private checkpoints, 17 GiB trial volume floor, the same 6.5 GiB and 86 C stops. No data download, external service or new paid order in this registration. Verify course disjointness, activation and paired restart before interpretation.

## Cases and checks

The primary panel includes two novel working tools for each of 12 tasks. They swap between the same two owners, in both assignments. Names and requests are previously unseen in the new training stream. No preceding answer. The 24 familiar controls are new requests with the original solution. Exact short answers receive the same facts in their own fresh histories. There is no story feedback from those checks. Old open-ended prose and ordinary tests use the same checkpoint. All tools in the custom task occur equally often as working and broken. Only their dependence on the task changes. The extra physical marker is a single word in the action sentence. It can miss valid alternatives. These are laboratory judgements of explicit action and consequence.

All six lesson files were regenerated locally. Commitments in [tinker_train.py](tinker_train.py). The exam and assignment seal is 8c8672f163c2bdb485989fd1e5eecc95c8d5dac3aa4cf0e4b627c05c9419113a. Per arm story answer counts including later turns matched exactly at 927,749 / 926,456 / 928,608 supervised pieces. Varied's shorter stream changed total supervised exposure by −21 / +74 / −7 pieces in over a million. Every practice action began in the second 256-tick segment. A separate 72-answer examiner check accepts the intended synthetic fixture and rejects swapped actors and wrong tools. These are checks of the examiner alone.

Use the earlier BRIAR environment with CIRCUIT_V2_HOME on TRIALS. Example commands from this directory follow. Run the examiner first with 1/parent and repeat that for 2 and 3. Each trained condition also needs both passes. Use separate processes and replace the tag with each seed and fixed or varied.

```
python -I -B tinker_deck.py INPUTS 1 2 3
python -I -B test_tinker.py INPUTS
python -I -B tinker_train.py INPUTS TRIALS pre 1/fixed
python -I -B study_reload.py INPUTS TRIALS tinker fit 1/fixed
python -I -B tinker_read.py INPUTS TRIALS exam 1/fixed
python -I -B tinker_read.py INPUTS TRIALS repeat 1/fixed
python -I -B tinker_scores.py INPUTS TRIALS
python -I -B test_tinker_public.py
```

The optional verified read path study_reload reads step 100 once, checks the complete digest and restores from those same bytes. The ordinary fit command is equivalent. Only use this loader on the local training file. It must pass independent replay of steps 101 through 110.

## Seed 1 • verified STORYPORT returns, both local exams

The [transfer table](metrics/tinker_transfer_001.csv) and [TALECHECK](TALECHECK.md) separate 48 altered assignments from 24 familiar controls. For training on one working tool per scene vs two, worker replies went 38→40, tool replies 21→41 (24 repaired, 4 spoiled), independent story form 37→35, and correct formed events 3→9 (8 repaired, 2 spoiled). All twelve grounded events across the two variants included a matching action phrase. The six-event advantage reached only that one part of the comparison. Familiar successes fell 10→8, complete opposed visits were 0→0, and no group of four passed. Ordinary conversations 25→22 with 21→29 unwanted replies. Neither writer passed. The hypothesised benefit for short answers was visible here, as was the concern over consistent sets. There is no three-seed result yet.

STORYPORT equivalent scoring uses `python -I -B storyport_read.py INPUTS TRIALS 1/fixed 1/varied`, `python -I -B storyport_scores.py INPUTS TRIALS tinker`, then `python -I -B test_tinker_public.py`. The earlier commands above describe local training. The verified remote fits each used 1,024 actual updates and 1,021,086 / 1,021,065 active labels. See [STORYPORT](STORYPORT.md) and [costs](COSTS.md).

## Seed 2 • the writer and its replies disagree

[Fixed → Varied](metrics/tinker_transfer_001.csv) on the 48 changed cases. Worker replies went 43 → 44, exact working tool replies 0 → 2, story form 26 → 34, credited events 4 → 7 (three repairs, no losses). Both got 7 of 24 events on the familiar cases. Neither completed the combined visit even once, or got an entire set of four changed events right. On the changed cases the median lengths were 305.5 and 314 words. Older complete visits went 29 → 30 of 192, with no unwanted replies on that panel. These are two endpoint comparisons after 1,024 updates, with step-100 restoration receipts and repeated local scoring.

The advantage on the direct tool question on seed 1 failed to replicate at anything like its original size. Despite some improvement in the writing itself, seed 2 gave the right short tool answer at most twice in 48 trials. A reply alone would underestimate the number of credited events. Reading only a good event would conceal the inability to answer the corresponding question. [TALECHECK](TALECHECK.md) examines those decisions again. Both writers failed. One start still outstanding.
