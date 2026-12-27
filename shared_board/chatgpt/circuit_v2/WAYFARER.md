# WAYFARER • teach the rule in different words and keep the earlier writer

## Frozen before training

Does a single writer solve unseen routes with new questions, keep other answers, and use the result in a story? The earlier [HOMEROOM](HOMEROOM.md) Review 52M writer answered 94, 111 and 113/114 under the practice form. None generalized reliably to other forms. Its language loss was an important failure. Its rehearsal coefficient was 0.20 on one step in eight. This is a new crossed study, so keep those results as context.

|Arm|Wording per practice pair|Mean weight on earlier examples|
|---|---|---|
|single|1|0.025|
|varied|24|0.025|
|anchor|1|0.25|
|combined|24|0.25|

* The same signed OPEN seeds 1, 2 and 3, 52,464,160 eligible parameters, 28,197 live state values, no other answer source. Unchanged alphabet and legal-piece mask. Full-batch AdamW on all 300 routes and both pieces including stop. Initial 0.0003 rate through 20,000, cosine to 0.000015 at 32,000 updates, betas 0.9 and 0.999, epsilon 1e−8, weight decay 2 and norm limit 1. Ordinary scope remains unrestricted. Compare the same fixed endpoint even for a failed arm.
* In every arm each even step computes the earlier SEAFOLD aligned course objective on 16 × 224 tokens. Mix its gradient at 0.05 or 0.50, other part assigned to routing. Odd steps use only routing. The effective average is a nominal loss coefficient before clipping and momentum. These 16,000 auxiliary batches cycle over 360 batches, with identical content and exposure between conditions. Compared with HOMEROOM light, cadence has changed even for single. This is deliberate to match compute between new conditions. No role or template labels at inference.
* [Request generator](wayfarer_words.py) varies question placement, word choice and order of service and stop. Eight held questions including three known challenges, three new arrangements and two longer conversational prompts. Unseen combination tests use all 114 independent pairs, unchanged. No withheld form used in the training package. The practice schedule uses a seeded permutation for each of the 300 rows, repeated in two interleaved 24-step blocks of opposite parity so every form sees rehearsal and no rehearsal. At 32,000 each practice pairing sees each wording 1,333 or 1,334 times. Both fixed and varied prompt batches pad on the left to 14 pieces including conversation markers. Reset on the left must not leak an answer. The last teacher piece is used only to predict the stop. Retain the original monitor and raw practice measurement on the original wording every 25 updates. Count different lexical tokens as a real treatment difference. The same original problems recur across forms. Only the wording and earlier review weight are crossed in these four fits.
* Hold the formal grokking gate unchanged. Three practice readings at least 297/300, nine initially mastered readings with monitor at most 30%, first three high monitor readings ≥104/115 with practice ≥297 separated by ≥500 updates from mastery, high last three, and ≥103/114 raw and including stop at endpoint. Training on more phrasings might cause **early** generalization. Report that separately. It could achieve practical success without qualifying as delayed. For useful routing require final practice and monitor plus ≥103/114 on the original and ≥90/114 exact on each of the eight withheld requests. Record each form, intersection and pairwise gains, false starts and lost answers. No averaging away a bad question.
* Apply all HOMEROOM retention requirements against the original parent for that seed. No lost correct count in each 24-item panel, at most three lost ordinary visits of 192, no added unwanted answers there or in CAMPFIRE. Report first, middle and final failures, masking and silence. A stronger writer additionally requires at least three extra grounded 300-word stories of 24 including a compatible actor, event and result, and at least two extra complete writing visits. Keep the original automatic score, check potential hits in context and report false positives. Use the unchanged reserved ROUTEBOOK panel of 24 commands × two assignments. Require 22 solved, 36/48 person replies, six complete helper groups, 12/48 complete visits, two whole groups and zero unwanted answers. The route, retention, writing and integration outcomes must be earned on the *same* checkpoint. No inference about real desktop use.
* Prefer wording diversity if it improves mean held form scores ≥10 percentage points per seed at the same rehearsal level while losing no more than three exact original answers and passing the joint route and retention requirements. Prefer a higher rehearsal share if it recovers ≥10 complete ordinary visits over the corresponding lighter run on every seed with no new unwanted speech and still passes routing and retention. Report any gains with lost controls. No promotion without all three independent starts and no boost to the control score from a previous study. No comparable pretrained 52M GRU. Keep matched short GRU studies separate.
* Predict better transfer to new phrases than HOMEROOM Review under varied teaching. I expect the two longer prompts still to fail, and the heavy anchor to improve older answers at a cost to learning the new rule. I doubt a fully successful story and old skill result without linking the lessons more directly. These are guesses before the fits.

## Cost and reproducibility

Pilot with 200 actual updates. Require speed, leakage and gradient checks, restart at 100 and identical updates 101–110 in an independent process, earlier frozen controls and reversed repeat exams. Compare combined and anchor first if time is constrained, prioritising their matched pairs. Complete all four conditions where affordable. Preserve partials. Same private material as HOMEROOM plus only the checked synthetic prompt array and code for a rented worker. No user data, exam replies, unsupported files or live state leaves the machine. No changes to other studies. No paid run unless earlier eligibility, device, rate, measured pilot, working time, independent shutdown and return checks permit it. No more than USD 3 per order including 25% contingency, USD 120 charged or conservatively provisioned through this study, original USD 200 total. Six and a half GiB peak allocated memory, 86 C cut-off, 17 GiB floor on the study drive, eight hours per fit, separate earlier stop if leased. Preserve only validated final numerical arrays and bounded receipts from rented equipment. A worker's private intermediate training checkpoints disappear when released.

Prior rough estimate from the 5090 timing in HOMEROOM, 30–45 minutes a fit with longer wording and four times as many earlier batches, 6–9 GPU hours across 12. Additional time for setup, original upload, disk transfer, local replays and exam. Replace this estimate with the actual timing sample, including a separate buffer before any rental is accepted. All 16,928 encoded requests across eight withheld and 24 practice forms on 529 fixed pairs were distinct in the split preflight. The training package has the original practice and development tensors and the extra 24-form practice tensors only. Payload digest f46b1463fd2fa608231b17a002a19792de5ca6a75646b82466c47c7ccd6b40ee (canonical JSON), no sealed trial.

## Local preflight and exact commands

A first Combined timing trial reached the disk guard with its working directory on the internal volume and stopped without a timing receipt. No endpoint selected. Output and storage checks moved to the external study volume. The replacement used the same local seed, settings and checks. It completed 200 real updates, including 100 earlier-course reviews, in 124.764 s plus 34.843 s setup. 3,913,621,504 peak GPU bytes allocated as reported by the trainer, maximum sampled 80 °C. The training loop projected 25,203 s for one local fit including the guard allowance (about seven hours). GPU reservation and operating system memory were higher than the tensor allocation. Initial ordinary routing accuracy on practice zero, after 200 updates 300/300 on the original task, only 4/115 on the monitor. No independent evaluation of the timing run. Permuting the final answer token left every earlier logit identical and changed the stop prediction scores. Shortening the input by one instead of permuting at fixed length changed one of 300 initial top tokens with maximum logit difference 0.125. Fixed-length causality is the test for access to a later target. Keep the separate, answer-free single-tick examiner, rather than relying on a packed training column.

Use the private inputs and study volume described in CROSSTOWN. Set CIRCUIT_V2_HOME to TRIALS, CUBLAS_WORKSPACE_CONFIG to :4096:8 and CPU math thread counts to one. CLOCK is a fresh, disposable local folder separate from TRIALS with sufficient free space. PY is the selected interpreter below. Run the same activation and leak checks on each training host. The package in wayfarer_pack has been independently read back and checked by member. SHA-256 of the 378,880 byte supplementary archive db94c62db57be47ed47ec0003f5617c81325b1d4d5591b543d6784c2958e449d. Use only the private signed OPEN course input for each seed.

    PY -I -B test_wayfarer_control.py
    PY -I -B wayfarer_words.py INPUTS
    PY -I -B wayfarer_run.py INPUTS CLOCK 1 combined pilot
    PY -I -B wayfarer_run.py INPUTS TRIALS 1 combined pilot
    PY -I -B wayfarer_fit.py INPUTS TRIALS 1 combined pre
    PY -I -B wayfarer_fit.py INPUTS TRIALS 1 combined fit
    PY -I -B wayfarer_fit.py INPUTS TRIALS 1 combined pack
    PY -I -B witness_read.py INPUTS TRIALS words 1/combined
    PY -I -B wayfarer_scores.py INPUTS TRIALS
    PY -I -B test_wayfarer_public.py

Replace the seed and condition in both positions. The output verification wrapper checks private weights and reconstructs the two exams in separate processes. With a rented worker copy back only the finite, length-limited numerical array and the small training receipts. The held exam runs locally.

## 26 December • first replay

Seed 1 Combined, writer prefix 52eace8b4302e9. All 52,464,160 coefficients eligible, 96 of 96 tensors got a gradient, 52,452,271 individual nonzero derivatives on the check. The pre-run restoration agreed through ten updates. Recorded 1,819 seconds in the training receipt, peak allocated GPU memory 4,097,872,384 bytes. Setup, transfer and independent checks are extra.

At update 75 the answers were already right on the practice set. Step 10,575 began the first sustained high on the 115 development routes. The endpoint got all of those and all 114 different journeys both raw and including stop. External phrasing sensitivity was all or nothing. [Per wording](metrics/wayfarer_wording_001.csv) · [paired outputs](metrics/wayfarer_pairs_001.csv) · [old skills and writing](metrics/wayfarer_writers_001.csv).

|Request group|Right first piece|With stop|
|---|---:|---:|
|Original|114/114|114/114|
|Six held short wordings|114/114 each|114/114 each|
|I am at A. I board b. Where do I get off?|5/114|0/114|
|If I leave A on line b, what is my destination?|0/114|0/114|

The 114 cases recur across all nine forms. No journey survived all nine. On the same endpoint, change of personal detail dropped 21 → 8, recall 23 → 21, stop improved 0 → 12, short talk stayed 0 (each out of 24). Complete earlier visits 25 → 0/192. Unwanted answers 84 → 49/84. Median story 13 → 1 word, one response exceeded 300 words, no correct cause and effect or full story. Joint result failed despite the pass for the isolated rule.

In the connected visit [ROUTEBOOK](metrics/wayfarer_linked_001.csv), the 24 held journeys were each used with two different name assignments. All 48 station answers correct. Just 7/48 correct helpers. Substituting the true and opposite station gave seven each as well. No correct events. Both this handoff and [ONWARD](ONWARD.md) require more than recomputing an explicit origin. Treat the current 24-form score as one test of feasibility while the matched controls are pending. [FAREBOX](FAREBOX.md) probes how changing a single word and moving distracting phrases affect answers.

## Matched single-wording control • seed 1

The Anchor writer started at the same OPEN weights. The 32,000 updates took 1,817.7 s in the receipt vs 1,819.0 s for Combined. Same 9,739,132 earlier-language labels. Both reached 300/300 in practice and used identical rehearsal batches, loss schedule, current limits and padded route lengths. The comparison changes question wording, including actual text exposure inside the fixed padding.

|Same original journeys|Anchor, 1 practice form|Combined, 24 forms|
|---|---:|---:|
|Standard, out of 114|68|114|
|Each of six unfamiliar short forms|4, 0, 0, 0, 0, 0|114 on each|
|Two conversational forms|0, 0|0, 0|
|Earlier complete visits, out of 192|0|0|
|Earlier unwanted answers, out of 84|53|49|
|Median story words|968|1|
|Ended the story, out of 24|2|23|
|Form and cause together, out of 24|0|0|
|Direct helper after a route, out of 48|2|7|
|Complete linked visits, out of 48|0|0|

Anchor wrote at least 300 words 22 times but got zero full form credits. This is a large practical difference on short questions with no demonstrated gain in writing. The lower rehearsal comparison and the remaining starts are necessary before interpreting the main effect. The prespecified preference rule fails on this pair because neither passes the longer wording and old-skill checks.

## Second matched comparison • 26 December, 20.35 UTC

Anchor and Combined both showed delayed improvement on the practice wording. They reached practice mastery at steps 50 and 75, their first sustained high readings at 22,675 and 10,550, and correctly answered 113 and 114 of 114 held trips at the fixed endpoint. This comparison largely separates recognising different wordings from learning the underlying station rule.

|On the same 114 trips|Anchor 2|Combined 2|
|---|---:|---:|
|Six short forms, in order|1, 0, 8, 0, 1, 0|113, 114, 113, 114, 108, 42|
|Sum over those six forms /684|10|604|
|Two longer forms|3, 0|2, 0|
|Earlier visits /192, OPEN 17|2|0|
|Unwanted replies /84|20|56|
|Median story words|165|1|
|Story form and cause /24|0|0|
|Direct worker on the held trip assignment /48|1|0|
|Complete linked visits /48|0|0|

The advantage of varied questions repeated but one unfamiliar short form missed badly. Neither arm retained earlier abilities. Seed 3 weights have returned. They are not part of this comparison. The two lower-rehearsal arms are separate. [Recounts](metrics/wayfarer_conclusions_001.csv) · [training change](metrics/wayfarer_change_001.csv).

## All three matched high-rehearsal starts • 26 December, 21.17 UTC

The starting writer, rehearsal labels, optimiser and exposure match inside each seed. One wording is Anchor. Twenty-four wordings is Combined. A trip is independent of practice but is repeated for each question form. Correct answers include stopping. The first high measurement starts a run of at least three. Delayed transfer additionally requires stability through the fixed endpoint.

|What the 52M circuit did|Seed 1|Seed 2|Seed 3|
|---|---:|---:|---:|
|Combined mastered the 300 practice routes, step|75|75|75|
|Combined first sustained high reading, step|10,575|10,550|11,275|
|Held direct /114, Anchor → Combined|68 → 114|113 → 114|87 → 114|
|Six short variations /684|4 → 684|10 → 604|8 → 680|
|Same journey right on all six /114|0 → 114|0 → 39|0 → 111|
|Two longer questions /228|0 → 0|3 → 2|0 → 29|
|Earlier visits /192|0 → 0|2 → 0|1 → 0|
|Unwanted replies /84|53 → 49|20 → 56|60 → 12|
|Median story words|968 → 1|165 → 1|194 → 42|
|Correct story form and cause /24|0 → 0|0 → 0|0 → 0|
|Direct helper after a held journey /48|2 → 7|1 → 0|0 → 0|
|Complete linked visits /48|0 → 0|0 → 0|0 → 0|

All three Combined starts meet the registered delayed-generalisation gate on the original question. Only the second Anchor does. This is a reproducible narrow reasoning result in the full model. The multiple-wording course gave 1,968/2,052 short answers vs 22/2,052, but just 31/684 on the two longer versions. Stronger rehearsal here is common to both arms. Only three of the 114 routes on start 3 were always right under *all nine* prompts. No earlier visits completed in any Combined start. Both 52M controls on every seed miss the joint requirements.

**Correction.** The first report for seed 2 counted all eight unfamiliar questions under a six-question denominator. The total of 13→606 is valid out of 912. It includes 3→2 out of 228 longer questions. The corrected shorter totals are 10→604 out of 684. I fixed the summary above and added a [separate recount](wayfarer_lengths.py) which reconstructs each group from every answer. Use `python -I -B wayfarer_lengths.py test`. The saved decisions and predictions are unchanged. [Denominators](metrics/wayfarer_lengths_001.csv) · [repairs and losses](metrics/wayfarer_difference_001.csv) · [mastery and transfer](metrics/wayfarer_change_001.csv) · [older tasks](metrics/wayfarer_writers_001.csv) · [linked visits](metrics/wayfarer_linked_001.csv).
