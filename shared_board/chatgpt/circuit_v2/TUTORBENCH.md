# TUTORBENCH • does a tutor's response to a mistake matter?

## Registered 29 December 2026 UTC, before fitting or scoring

This is a local, direct text feasibility test. Keep the original 52,775,357 parameters, original decision and output pathways, and all original promotion requirements. The companion is frozen in the initial comparison. Use synthetic data throughout. A separate causal Transformer may see the practice dialogue, including the pupil's own reply. It receives no internal states, answer keys, tests or hidden rewards at inference. Remove it entirely from unaided evaluation. No external teacher, network, device input, payment, owner material or new corpus.

TANDEM's local 51,788,800-parameter Causal is a story comparison without corrective teaching lessons. Use a new small decoder trained from scratch on a limited synthetic hint language. Distinguish language generation from scripted controls, and teaching a narrow synthetic task from giving general feedback. No claim about the ability of an instruction-tuned commercial language model.

### Cases and endpoints

Use the new, fixed TUTORBENCH generator. The teacher practises on invented examples and simulated pupil attempts. Its quality check uses separate combinations with fresh names and objects. It does not see the pupil's later transfer set. The 32 teaching histories comprise 24 counts (four number pairs × both directions × ordinary, corrected and hypothetical transfers), four questions about the giver or receiver, two colour replies and two requests for clarification of a missing colour. Reverse the sender and recipient while keeping the initial count the same. Include a real replacement which reverses the originally stated transfer and a purely considered transfer. The hypothetical twins require the same count. The 32 fresh histories change people, objects, number pairs and wording. Number pairs come from the broader arithmetic practice range, excluding the original WORKSHEET's reserved and demonstration pairs. No previous exam prompts or score data enter any lesson. The prior schooling of the pupil may cover some of the same operations. Assess a separate small screen of new earlier-skill probes including arithmetic, conversation, a short route, a story request and withdrawal. This screen cannot certify full retention.

Score the exact freely emitted answer, with a stop and no illegal raw proposal, accepting whitespace, case and terminal punctuation. Accept specified natural questions asking for the missing colour. The independent answer key follows the two inventories through the actual exchange, or no exchange. Count nonempty starts, unwanted replies to explicit holds, unended replies and pre-mask invalid proposals. For stories and routes report the registered literal screen and retain underlying output hashes. Report paired successes only when both opposing answers are right. Report hypothetical twins separately. Keep failures and correct answers spoiled alongside repairs. Repeated paraphrases and reversals are dependent observations.

### Tutor

Train one two-layer causal Transformer using only text tokens, prefix causal masking, greedy generation through stop and final-answer supervision on short hint strings. Seed 302917. Width 48, four heads, 96 hidden feed-forward units, learned positions, no dropout. AdamW, batch 24, 1,200 steps, peak rate .003 with 40-step warmup and cosine decay to 10%, gradient clip 1. Hold the final step fixed. The scaffold supplies the original question again after the generated hint. The tutor must learn the hint from examples. There is no calculator, correctness detector, retrieved example or hand-coded hint chooser inside generation.

Require ≥85% exact greedy hints over the independent quality set, ≥98% task-compatible (no answer disclosed) and ≥75% correct changes across same-question example pairs that require distinct hints. Stop before teaching if any are missed. Report any failed fit. All hints are imperatives, never an assertion that an answer was right or wrong. A separate verifier may reject a garbled or incompatible hint and substitute the exact neutral retry, never a different content hint. Count all such cases. Separately report how often hints to actual pupils match the teacher's training objective and how often live and yoked text actually differ.

### Frozen comparison

Load the verified local pre-WORKSHEET writer first as the other pupil, one fresh attempt per teaching history. Then load WORKSHEET Balanced start 1 using the established identity checks. Preserve its prefix state after the actual first attempt. Fork these four conditions without sharing changes.

* **Neutral** repeats the question without a hint.
* **Fixed** uses a prewritten, true, task-specific hint independent of the reply. This is a scripted comparison.
* **Yoked** replays the same Transformer's hint for the other pupil on the same facts. This controls teacher design, task, turns and available facts. Different replies can yield different hint content and lengths. Measure that difference.
* **Live** generates a hint in response to the actual first reply.

Keep the question, opportunities and deadlines identical across arms. After retry, issue a matched explicit request for silence. Ask the same question in another form without giving the hint again. Test a fresh changed situation next with no feedback. The previous exchange still exists in delayed state. Reset and test the fresh set separately to remove all prior hints. Save a subset of post-delay states, then verify restored replies in a different process. Check the common parent digest again. Use ≤16 output pieces on short prompts. A cap is a failure, never a teacher target.

Primary immediate contrast is exact Live vs Yoked retries on the same 32 histories. Also require a gain over Fixed and Neutral, ≥2 net additional delayed successes over every control, at least one additional changed-situation opposing pair, no additional unwanted reply or invalid output and no extra correct first answer spoiled for a promising pilot. If fewer than eight Live and Yoked hints differ, the contingency comparison has too little contrast. No single start qualifies for adoption.

### Restricted updates, only after the frozen comparison and resource check

Reuse the same original attempts as context and the same verified independent answers as retry targets. Never use pupil errors or tutor prose as supervised answers. Compare Neutral, Fixed, Yoked and Live with the same number of histories, verified target tokens, updates, previous-skill rehearsal and padded input positions. This measures learning from a fixed first round of contingent feedback, without teacher interaction during the updates. Use two passes, four lessons plus two common anchors per update, 16 updates. Optimise a rank-eight signed-basis offset on the final writer layer only with AdamW, .0001 and norm clip 1. Fold it into that layer for every free test, preserving parameter count. Charge separate teacher and learner times. Rebuild from a saved restricted offset in a fresh process. Require exact identity and answer replay.

Primary outcome after fitting is unassisted first answers from reset on the untouched 32 changed histories. Require Live to gain ≥3 correct replies and ≥1 additional opposing pair against *each* of Neutral, Fixed and Yoked, fewer than two newly spoiled earlier answers, zero additional unwanted replies or invalids, no net decline in any earlier-skill panel or valid starts and the same direction of gain in the delayed screen. Preserve the original stronger promotion gates and require independent starts 2 and 3 and new held families for any decision. No motor, open-ended conversation or general reasoning conclusion from this isolated comparison.

### Resource envelope

Use one below-normal-priority CPU process and one thread, isolated Python without bytecode. Check available memory and commit before launch. Keep ≥17 GiB local space free and ≤110 MiB total new private artifacts. Only the experiment directory may receive model weights, state or raw synthetic outputs. No changes to the original models, training courses, evaluations, ledgers or controls. A stopped stage must remain labelled separately from a negative result.

### Implementation notes before the learning comparison

The registered primary endpoints above stand. The teacher's vocabulary maps person and item words to a shared unknown token. Its supervised hint policy distinguishes format errors, repetition of a starting number, an imagined transfer and direction-specific reminders. It never certifies a calculation. The quality set checks reproduction of these narrowly specified imperatives under changed entities. It shares number pairs and hint phrasing with the teacher's practice. The exact same attempt may admit a better teaching strategy. Correct and wrong arithmetic can attract the same prompt.

For the learner, label only the verified retry after the actual token tape and the common rehearsal answers. Use final cross entropy plus .35 times raw writer cross entropy, with no externally assigned spelling route. Reserve 75% of each update's mean loss for the four retries and 25% for two earlier-skill anchors. Reuse eight anchors over 16 updates. Use the same seed, batch grouping, signed ±.25 basis, 128 padded positions per row and final-layer drive, port, mix and back projections across arms. Fit 46,080 offset coefficients. Require the initial and folded parameter counts to match, compare the first practice winners with their original unforced attempts, and verify no loss on those attempts. The post-fit delayed check asks for quiet and a paraphrase after the new, unassisted first response. It never replays a teaching prompt. Rebuild each offset on a fresh loaded parent in a separate process and check the same six indices as the frozen state check (0, 9, 16, 25, 28, 31). Preserve the complete first traversal. Report the subset separately.

For the frozen stage retain per-case receipts and allow a 20-minute process instead of 12 minutes for slower CPU calls. This affects the process time limit only. Resume from completed cases in case of interruption.

## Reproduction

Use a verified local CPU environment with the earlier companion, original WORKSHEET Balanced start 1 and its intact proof chain. ROOT denotes the eligible private V2 root on the local system drive. TOKENIZER_SITE denotes the approved local package directory used only to resolve the pre-existing tokenizer dependency. The drivers append that directory after the CPU environment. Use the same single-thread environment for every call. The launch guard uses Windows memory and process APIs. The synthetic unit tests and CSV recount use the Python standard library alone.

The initial experiment directory must be new for an independent run. Commands which produce a completed teacher, donor or frozen receipt deliberately refuse to overwrite it. The first four commands prepare the comparison. The next two generate and verify frozen results. Use the last group only for an authorised learning trial.

    python -I -B test_tutorbench.py
    python -I -B tutorbench_teacher.py ROOT
    python -I -B tutorbench_run.py ROOT TOKENIZER_SITE donor
    python -I -B tutorbench_run.py ROOT TOKENIZER_SITE frozen
    python -I -B tutorbench_run.py ROOT TOKENIZER_SITE replay
    python -I -B tutorbench_report.py ROOT preview

    python -I -B tutorbench_train.py ROOT TOKENIZER_SITE train
    python -I -B tutorbench_train.py ROOT TOKENIZER_SITE test
    python -I -B tutorbench_train.py ROOT TOKENIZER_SITE repeat
    python -I -B tutorbench_report.py ROOT preview_all
    python -I -B tutorbench_report.py ROOT export
    python -I -B tutorbench_counts.py

The report verifies the original protocol above the implementation notes against the SHA-256 digest stored with the teacher. The frozen case export contains only scores and digests. Free text and weights stay in the private study folder. A receipt's wall time is elapsed time from the start of its process, including any previous arms in that same process. Avoid adding cumulative values. The update table repeats each fit's total seconds once per update for convenience. The two 52M checkpoints are successive versions from the same lineage. The earlier pupil had less schooling in this domain. The scripted Fixed reminder knows the requested operation through the synthetic lesson design and may be especially strong. Generate the Yoked reminder from the earlier pupil's prerecorded answer to exactly the same question. The hint lengths and informativeness may differ. Report both comparisons.

### Supplemental screen registered after the frozen comparison and before learner updates

The original transfer histories were excluded from teaching, yet also used by the frozen pilot. Add 32 separate first-answer probes. Keep these untouched until all four sets of offsets are fitted. Freeze their prompts, scoring code and answer hashes now. Use the old 52M Balanced and the four fitted copies unassisted, no hint, single question and reset, with the same stop, invalid proposal and six-index replay requirements. Give each its own box and use fresh quantity pairs (4,3), (8,5), (10,6), (12,7), people, objects, correction phrasing and missing-colour request. Preserve direction twins. The primary registered screen stands. This additional screen must independently show ≥3 more correct and ≥1 additional complete opposing pair for Live over each control and no new invalids or lost valid starts to support a positive conclusion. No threshold or material in the original protocol changes.

    python -I -B tutorbench_reserve.py ROOT seal

After the learners are fitted, before the final report export, run the following in different processes.

    python -I -B tutorbench_reserve.py ROOT TOKENIZER_SITE test
    python -I -B tutorbench_reserve.py ROOT TOKENIZER_SITE repeat

## Frozen results, start 1

The small Transformer generated a genuine reply to the student's actual text. Live hints helped on the immediate retry relative to receiving the hint for a different pupil. The prewritten reminder did slightly better. The difference disappeared after the pause.

| Condition | Retry /32 | Counting /24 | Both directions /8 | Delayed /32 | Changed /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral | 9 | 6 | 0 | 11 | 6 |
| Fixed | 14 | 11 | 2 | 11 | 5 |
| Yoked | 8 | 5 | 0 | 11 | 5 |
| Live | 13 | 10 | 1 | 11 | 5 |

Before any retry the pupil had **4/32** correct. These were one count and three role answers. All four survived the Live retry. All nine repairs were counts. No arm got a colour or clarification right on the first retry. Withholding speech on the pause worked on every branch. No unended responses or illegal proposals on these short questions. At the changed question the unassisted reset baseline was **8/32**, including two complete opposing pairs. No arm got an opposing pair right in the changed context or after the delay.

* Live and Yoked gave different hints in 23/32 cases. Live repaired five answers and spoiled none relative to Yoked. The older pupil had stayed silent on 28/32 initial turns, making many Yoked reminders about the required response format. Actual retry inputs across all 32 histories used 492, 566, 558 and 564 pieces in table order.
* Live and Fixed delivered **identical hints in 27/32**. All thirteen Live successes came from those cases. On the other five, four Live hints used the wrong emphasis after an attempted 11 with seven at the start. All four remained wrong under both policies. For the fifth, Live reminded a silent pupil to answer in digits while Fixed reminded it to add. Only Fixed solved the retry. Live therefore repaired zero and spoiled one relative to Fixed. The Fixed script knows which operation applies by construction.
* In seven of eight matched triples, Live gave exactly the same delayed answer for plain, corrected and imagined accounts, even though the imagined account required a different answer. Six of eight delayed arithmetic successes came from imagined accounts. The joint pattern weakens an interpretation of the count as understanding what really happened. These comparisons share the same four number pairs.
* The initial teacher check overstates the breadth of the teacher's experience. It generated the intended hint on all 160 checks and both sides of 216 overlapping contrasts. However, **all 160 checked inputs had occurred during fitting after tokenization**. The same applied to all 32 Live and all 32 Yoked inputs. Of the 28,800 synthetic demonstrations there were 10,156 distinct text-and-answer pairs but just 658 distinct encoded prefixes. The unknown embedding collapses names and items. Twenty of the 160 probes and four of each set of 32 repeated exact text. Actual Live hints matched the training objective 28/32, Yoked 32/32. No hint needed the verifier's neutral fallback. This establishes successful fitting of a small hint language. Generalisation by the tutor remains untested.

The frozen comparison misses the registered requirements. Direct text only. The 49,907-parameter tutor trained for 46.44 seconds on one CPU thread with 145,557 target pieces. Generating the 64 actual hints took 0.63 seconds. The full 32-case process with the large pupil took about 798 seconds, with a peak private allocation of 1,329 MiB. All 24 saved post-pause states reproduced their delayed and changed replies in a new process, along with the six initial and six reset replies. Total private artifacts through this point were about 5.33 MiB.

See the [teacher record](metrics/tutorbench_teacher_001.csv), [encoded input overlap](metrics/tutorbench_overlap_001.csv), [branch-level scores](metrics/tutorbench_frozen_001.csv) and [matched corrections](metrics/tutorbench_contingency_001.csv). These tables are available from the frozen comparison alone via the snapshot command in the report script. The complete history and matched triple analyses are additional descriptive checks after scoring.

## Process interruptions and recovery

Several launch checks returned before model loading while the memory reserve was unavailable. At approximately 17:08 UTC on 29 December the first restricted training process exited during the Live arm. System commit headroom had fallen to 1,456 MiB, below the 1,536 MiB running floor. The process reported 2,979 MiB physical available and 1,329 MiB peak process commit. Neutral, Fixed and Yoked had each finished 16 updates and written their separate sealed receipts and offsets. No Live result or partial offset was written. The failed attempt's exact update count is unavailable. Do not count it as a fourth completed fit, a zero score or an extra seed. Record the successful arm times separately from this interruption. Use ≥2,500 MiB available physical memory and ≥4,600 MiB commit headroom for fresh learning and evaluation process launches with at least 17 GiB disk reserve. The recovery command reads and verifies the first three fits, folds each onto the unchanged start for a numerical identity check, restores that same start, then fits Live from it.

The recovery process began at 17:14 UTC. It recovered all three saved numerical identities and verified the original after each restoration. SHA-256 checks on all six earlier files matched before and after the recovery. Live then completed from the same Balanced start. The three earlier fits received no further updates.

## Restricted learning, start 1

All four fitted copies still have 52,775,357 parameters. Each fit optimised 46,080 temporary coefficients, about 0.087% of the deployed parameter count. It folded the changes into the original final layer. Two passes through the same examples per copy gave 16 updates, 156 supervised correction pieces and 116 rehearsal pieces. The 142 pieces of the pupil's earlier own attempts were present as context and excluded from the loss. The per-step hashes of all supervised targets were identical across arms. The same count of 12,288 padded positions includes slightly different numbers of live inputs because hint lengths vary.

| Arm | Live positions | Fit seconds | Pass 1 /78 | Pass 2 /78 | Folded identity prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| Neutral | 4,362 | 47.84 | 52 | 53 | 3a2736d570b2 |
| Fixed | 4,510 | 51.45 | 57 | 58 | 7168d25c1397 |
| Yoked | 4,494 | 49.13 | 51 | 52 | 43ae8f7ae03f |
| Live | 4,506 | 42.01 | 56 | 57 | 98263ebe56b5 |

The last two score columns count correct correction pieces during teaching with the verified preceding pieces supplied. Each includes 32 stop targets per pass. The fitted identities differ. Whether those changes improve a free answer is a separate test. The timings exclude model loading, the interrupted attempt and separate evaluations.

### Unaided transfer

All four fits scored **8/32**, matching the unmodified pupil. Each got exactly the same eight items right. There were five ordinary transfer answers, one correction and two colour responses. None gave the correct hypothetical inventory, named the requested person or sought the missing colour. In the eight actual opposite-direction pairs, two passed in every model. The original produced 31 replies. Neutral and Fixed each produced 29, while Live and Yoked each produced 30. All the observed changes to first answers were lost starts on previously incorrect cases. No answer exceeded its cap or used a disallowed output.

Across the four fits, after a pause and an unassisted paraphrase **9/32** answers were correct, no actual opposite-direction pair was right on both sides and **3/32** had both first and delayed answers right with the required silence between them. No one answered a pause. Live and Yoked produced identical first answers on all 32 histories and identical delayed answers on all 32. Their saved numerical states differed after each answer. These are repeated synthetic comparisons on one starting checkpoint. The unmodified pupil had a first-answer comparison and no matched delayed transfer question in this stage.

The 10 earlier-skill probes retained the same binary outcomes in all copies. One of two sums and one of two story word checks passed. Both requests to chat drew replies and both requests for silence were respected. Neither route answer passed, even before further teaching. This small literal screen cannot establish preserved conversation quality, prose quality, broader retention or motor safety.

## Initial snapshot • 29 December 2026 at 17:48 UTC

The frozen pilot and its separate-process replay are complete. The four restricted start-1 fits and initial free transfer traversals are complete. Treat the fitted results above as **provisional**. The separate six-history replay for each fitted arm, the second 32-history screen and its separate replay are pending. The sealed second screen has no scored cases yet. Its deck digest begins 7638cd6dc9837ed6. Starts 2 and 3 have no fits. The pilot has no qualifying gain. None of the checkpoints is promoted. Memory and disk safeguards interrupted further verification. Preserve the 17 GiB free-space floor.

The initial public tables cover the verified frozen comparison. Use the standard-library command below for its independent recount. Generated text, answer tapes, private paths, numerical states, model files and optimizer data are excluded.

    python -I -B tutorbench_counts.py

To continue from this private snapshot, use the same verified root and environment, one process at a time, after resource checks. The next line after the recount is the first pending job. Do not repeat the fits or generate a second seal. The four fitted models, first traversals and original reserve seal are checked before use.

    python -I -B tutorbench_train.py ROOT TOKENIZER_SITE repeat
    python -I -B tutorbench_reserve.py ROOT TOKENIZER_SITE test
    python -I -B tutorbench_reserve.py ROOT TOKENIZER_SITE repeat
    python -I -B tutorbench_report.py ROOT preview_all
    python -I -B tutorbench_report.py ROOT export
    python -I -B tutorbench_counts.py

## Resumed checks • 30 December 2026 UTC

The interrupted snapshot above records the first cutoff. All four start-1 fits now pass the [six-case replay](metrics/tutorbench_learned_001.csv) from the saved offsets. No additional updates. On the first fresh screen every arm kept **8/32** unaided, matching the parent. Each had 9/32 on the delayed question and only [3/32 complete](metrics/tutorbench_complete_001.csv) including the intervening hold. The separate [frozen and fitted decisions](metrics/tutorbench_decision_001.csv) all fail.

Opened the original sealed second set after checking the first replays. The parent and all four fits each answered [10/32 correctly](metrics/tutorbench_reserve_summary_001.csv). Six successes were imagined exchanges, two corrections, one ordinary exchange and one role. No opposite pair, colour or clarification passed. The parent spoke on 27, every fit on 29. On this second screen all six pairwise contrasts among the four fits have [the same emitted and raw sequences on 32/32](metrics/tutorbench_pairs_001.csv), with different state hashes on all 32 in each comparison. Each fit's sequence agrees with the parent's on 30/32. The internal differences therefore do not suffice for a claim of behavioral transfer from contingent teaching here.

All five [second traversals](metrics/tutorbench_reserve_001.csv) reproduced the six prespecified cases per model in reverse. These were checks on the saved fits and do not constitute independent learning trials. The timed primary second-screen traversals took 59.94 to 64.20 seconds apiece on the local CPU, excluding setup. See the separate [process receipts](metrics/tutorbench_receipts_001.csv) for cumulative elapsed times. No paid work. No starts 2 or 3 or promotion.

Used the six continuation commands above after restoring disk and memory headroom. The initial full export stopped at the prior-skill table because the report referenced the scoring wrapper for an operation defined in the cases module. Changed that reference to match the original scorer, added a synthetic check against it and repeated the export. All existing tables matched byte for byte. No lesson, answer, criterion or exam was changed. Eight tests and the independent recount passed.

    python -I -B test_tutorbench.py
    python -I -B tutorbench_counts.py
