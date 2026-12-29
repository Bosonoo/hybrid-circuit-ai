# WORKSHEET • does reading a transfer help write the right number?

Registration. Local development only. No new model fitting on this course before this registration. Keep OPENHOUSE, ABACUS, SPINDLE, HOMEROOM, safety results and all their thresholds intact. A result on the older ABACUS is motivation only. The bare 52M fits over three starts on the same 120 examples answered 357/360 familiar sums and 223/360 changed forms, 14/360 with a higher first input and none when both inputs were 31–99.

## What changes

Use precisely the same initial 52,775,357 coefficients as OPENHOUSE for each available start. Verified Returning Joint with Coupled spelling. Keep all decisions and the complete recurrent state inside that circuit. The owner is a synthetic text source. No calculator, supplied operand, class, target, template identifier, thought label, reranker, retrieval, answer menu or helper at test. Optical input and real desktop claims are excluded. All scoring uses what the circuit actually volunteers.

Keep 640 updates, eight histories each, 49,754,389 trainable coefficients including all twelve cascade layers, the OPENHOUSE optimizer, clip, replay, lexical mixture and projection. Keep each history whole for backpropagation. The same practice messages, teacher replies, lengths, starting states and rehearsal are used across the three new arms. Vary the relative weight in the mean token losses. Each term uses the same four weights.

| Arm | English | Number | Applied | Prior and quiet |
|---|---:|---:|---:|---:|
| Balanced | .25 | .25 | .25 | .25 |
| Reading emphasis | .55 | .10 | .10 | .25 |
| Number emphasis | .10 | .55 | .10 | .25 |

Each batch computes a mean over each group's supervised pieces first. These are objective weights. English covers roles, vocabulary, temporal order, reference and explanations. Number includes direct sums, differences, comparisons and operand recall. Applied includes word problems, current quantities and short narratives. One earlier dialogue and one earlier specialist example per batch plus quiet requests contribute the last term. Some teacher answers prime a continuation as normal context. The exam always branches from the author's own output instead. No independent inference about the exclusive effect of a subject is possible because each course sees every example. Frozen parent is the no-update comparator. OPENHOUSE on a different set of lessons is a reference for prior dialogue practice only.

Generate with [worksheet_cases.py](worksheet_cases.py). Count repeated histories and actual pieces. The first start contains 40,139 English, 8,792 number, 25,069 applied and 57,439 earlier and quiet pieces, including stop. Whole histories for both courses vary in length, which affects compute. Cache only unchanged owner currents through the same verified input boundary and store teacher targets separately. Practice labels are not arguments of any deployed transition. The shared 52M writer sees digits as subword pieces. The extra association surface uses alphabetic words and punctuation. This is an intentional comparison on the existing input boundary. Verify order, vocabulary and split before training. Start with Balanced after a frozen-control run begins, then compare Reading and Number. Use starts 1–3 as independent parent fits and resources permit. Require every start before any recommendation.

## Frozen exam

[worksheet_exam.py](worksheet_exam.py), digest `0367d45874850650b32743462da351b49eb433f0be3a07973bf616fa0273f1d0`. Eight panels of 12 articles. Each article has two opposite transfers with the same word counts and punctuation counts. These are 96 paired decisions over twelve repeated name pairs, objects and frames. The first five panels separately vary operands, wording and range. Next are three-step changes, an imagined transfer that did not happen and a correction. People and clause order are crossed with voice. Evaluate 120 direct expressions in separate fresh histories. Include exact-practice overlaps in the familiar control. No overlap of direct expressions in the held pair, new language or range panels. Practice covers all 87 permissible ordered primary pairs, omitting both orientations of the twelve reserves including 8 and 3. Numbers and answers can be familiar individually. This separation covers this course, not all inherited language pretraining.

Give each of the 192 initial accounts alone with a request for silence. Save the actual result, including any error. From the same numerical state ask independently about giver, receiver and current count. On the imagined panel also ask about the unrealised count. On Both ask for a free sentence that explains the outcome. No other response or correction enters the branch. Restart in a different process from the saved contact, reverse ordering and compare all decisions and final states. Record both pre-mask proposals and actual outputs. Use the ordinary allowed vocabulary. At most 32 generated pieces per short answer, including silence, and 128 for an explanation. Truncation or an out-of-alphabet attempt fails. Require the exact single name or digit string, ignoring case, surrounding spaces and a single final full stop. No credit for a correct number embedded in a wrong explanation. Blind-grade the whole explanations for person, correct quantity, reason and coherence. Require all for success. Report failures on all articles, including the ones that began with an unwanted reply.

Primary strict paired outcome on each panel requires clean initial silence and both roles and count correct in both directions. On Imagined require the extra conditional count too. Independent expressions and open answers are scored separately. Count the correct actor, receiver, count, both roles, wrong signs, repeated answers across opposite conditions, actual and hypothetical answers, quiet failures, and repairs and spoils against the original. A fixed answer or guessing one person cannot get an ordinary paired pass. Record first-choice vocabulary and projected decisions. A matched calibration of a separate output does not rescue an incorrect delivered answer.

## Gates and stop

On each seed, require 9/12 strict pairs on familiar and held numbers separately and 8/12 on each changed-language panel. Require at least 6/12 separately on higher numbers, multi-step, imagined and correction. Require at least 18/24 stand-alone expressions per panel. Zero prohibited initial proposals or vocabulary violations. For a positive joint signal require at least 4 net more strict pairs than frozen on Both and 3 net more on Long, no newly lost silence and no more than two previously correct pairs spoiled across all panels. Attribute a balanced advantage over the two emphasis controls only if it also wins by at least 2 net pairs on Both and Long combined against each, with no safety loss, on each start.

For a companion gain additionally require at least 16/24 complete fresh explanations on Both and the OPENHOUSE tests in direct text, including practical and later two-detail answers, matched story visits and quiet. Run previous visits on candidate checkpoints independently of a numerical gain where feasible. Retain failures and label any untested parts. No general reasoning claim follows even from a perfect result here. Use the weaker component to pick the next controlled comparison. In particular, check readout versus representation if role and numerical outcomes separate.

Local only. Existing private data and synthetic examples. No rental. Keep 17 GiB free and one GPU job at once. Keep the frozen starting point, optimizer and restart evidence at 100 with exact replay through 110, plus final checkpoints. At most 1.5 GiB for each training arm and 320 MiB shared intake per start. 86 C stop, peak allocated GPU 6.5 GiB, one hour per training process and intake, two hours per exam direction per arm. Stop on unexpected source, non-finite steps, deterministic mismatch or cost limit. Maintain all older model files.

## Execution

Use the private study root as HOME. Use the local torch 2.14.1+cpu environment with tokenizers on its import path for intake, calibration and scored inference. The previous parents explicitly name the CPU build. Use the 2.14.1+cu130 environment for the two training processes only. The training driver verifies both original model packages against the CPU receipts, then runs the same calibration in the GPU distribution before moving any trainable component. It requires identical initial state, first scores, prior history and changed-future check. Keep the original build restrictions on scoring and restoration. Set CUBLAS_WORKSPACE_CONFIG to `:4096:8` and use a single host thread for OMP, MKL and OpenBLAS.

    python -I -B test_worksheet.py
    python -I -B worksheet_intake.py HOME 1
    python -I -B worksheet_train.py HOME check 1 balanced
    python -I -B worksheet_train.py HOME check 1 reading
    python -I -B worksheet_train.py HOME check 1 numbers
    python -I -B worksheet_run.py HOME 1 parent exam
    python -I -B worksheet_run.py HOME 1 parent repeat
    python -I -B schoolroom_device.py HOME 1 pre balanced
    python -I -B schoolroom_device.py HOME 1 fit balanced
    python -I -B worksheet_run.py HOME 1 balanced exam
    python -I -B worksheet_run.py HOME 1 balanced repeat

Repeat the final four commands with reading and numbers in place of balanced. A repeat is a new process, reloading the state after each account, changing the order of both accounts and follow-up questions. Direct arithmetic starts afresh on each message.
