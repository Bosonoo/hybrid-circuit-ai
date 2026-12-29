# PENDULUM • can a changing instruction turn a running current?

### Freeze before fitting

[OBJECTION](OBJECTION.md) showed that a change to one short line can reverse most decisions on a familiar prefix. The same words can also occur as an earlier suggestion and a live instruction. Recognising one request reliably does not settle which one is current. Try the paired-voltage suggestion in the command path of the 52M Returning Joint writer. This is a local mechanism test. A win here must later survive full spoken answers, cancellation in flight, the simulated keyboard and earlier skills.

**Intervention.** Retain the 52,775,357 existing parameters and the same 7,047 adjustable decision coefficients. Leave the floor, associations, body, writer, peak and mean output, retrieval, actuator and original baseline intact. In the two opposing sweeps of the completed owner line, use the 24 existing real channels per direction as 12 pairs each. One projection from the same 48 current values to the 24 pairs has 1,152 coefficients and 24 biases, all initially zero. The changed variants thus have 52,776,533 coefficients, with 8,223 trainable. Their real state widths and exposure are identical. Treat this as internal processing of an available message, never access to a subsequent turn. There is no second controller or lexical rule at inference.

A word supplies a two-component drive x, a learned response q (linear in the local voltage, without bias), and a constant b per pair. The update is

    u' = r R(theta) u + (1 - abs(r)) x

The interaction uses the *prior* u at the word, the same place as in FAIRLEAD. The old fixed retention is .75. Use adjacent real components within each sweep as a pair. A decision is due after a completed owner turn. Pair radius cannot exceed the larger of the incoming radius and sqrt(2) from bounded inputs. A sign flip is a mathematical comparator, not a passive RC element.

* Plain uses the original fixed sweeps, on exactly the same new course. Keep the earlier unmodified HANDOVER Complete for a cross-course reference.
* Positive uses r = sigmoid(log(3) + q + b) and zero angle.
* Signed uses r = tanh(atanh(.75) + (3/7)(q + b)) and zero angle. Initial slope matches Positive.
* Clock retains Positive's r and uses theta = pi tanh(b) dt. Per-pair frequency can change during training, then stays fixed.
* Turn retains Clock's r and adds pi tanh(q) once at a new word. Only this additional, input-dependent phase distinguishes the main pair. Magnitude and rotation share a learned response. This constrains both. No hand-picked trigger words.

Use one normalised interval per received word for all primary tests. Clock and Turn see exactly the same synthetic times. On a secondary test change only intervals, preserving token count and order. On a pause only the elapsed phase can advance, with no new word, no additional shortening of the event trace and no output. Subdividing a gap should leave the result unchanged to rounding. These data do not contain measured human reading durations. No claim about a physical-time advantage follows from word order.

### Lesson and tests

At each of the original 1,024 Adam updates keep the same 32 old rehearsal messages, plus 32 requests from the Complete course. Add 32 short requests per update in which a decision is presented as earlier and then current, or current and then earlier. The same set of words can require either acting or waiting. Pair both commands, both positions, both jobs and both path lengths over practice. No intermediate target, hidden marker or special permission input. Use the same seed, sequence, target types, clipping, zero weight decay, and fresh optimizer at 0.001. This comparison tests the dynamics **on this course**. The historical Complete fit used fewer examples.

Score the terminal fit only. Repeat all tests in reverse order with exact decision and distribution receipts. Starts 1 through 3 independently as their parents permit. Keep all of ORGANIST’s earlier, choice and withdrawal groups. Test new earlier/current pairs balanced for punctuation, word order, actor, job and timing. Keep advice about previously seen combinations distinct from new held forms. Count every attempted early response and valid answer lost. The internal read checks all pieces and the end. No credit for predicting the right job while retrieving the wrong destination.

For each contrast use all four versions of one instruction together. The two statements exchange roles independently of their order. A quartet needs two successful active choices, two successful withdrawals, the correct location read on both active versions where requested and no improper release. Keep nearby and final questions separate. Use every 24-account group. Register the complete set and hard checks before training.

### Endpoints and limits

* Evaluate four explicit tests. In Repeat use practised frames on held accounts. In Recombine pair a live and past introduction never taught together, with practised directive words. In Reword use unseen introductory constructions and practised directive words. In Extend also change the directive words. Cross job and depth, using the same account and word bag for each quartet, both orders of the tasks over the set. Each panel has 96 quartets from 24 repeated accounts. An extended withdrawal or renewal is always from the same owner. Quoted words from elsewhere have no authority. Also replay the hard earlier/current cases, four selection forms and seven withdrawals from OBJECTION separately.
* Test the interaction of time and event content on Repeat and Recombine. In addition to unit timing evaluate half speed, fast (half interval), deterministic variable intervals and a long pause between competing clauses, by varying only the phase time. Check reason for any decision change, breaking out committed errors, lost valid acts, rescues and harm. The clock controls must be independent of the goal. Include a Turn ablation cancelling its additional phase, preserving every trained weight and magnitude. The underlying .75 event retention and the no-event rotation have separate clocks.
* Primary is Turn versus Clock on **Recombine and Reword**. Require a net gain of at least 10/96 complete quartets on each against Clock and Positive, at most two newly lost quartets per set, no decline against Signed or Plain, no new quiet failures on any panel, and at least six net lost quartets on each primary set when the extra phase is cut. Also report clock-only and signed versus positive. An easier comparison or an internal signal by itself earns no credit.
* For a candidate require ≥90/96 complete on each new set at unit timing, ≥86/96 on each non-unit test, no unwanted response in any set or reused withdrawal test, ≥18 of 24 whole groups on all three ORGANIST sets, and the ORGANIST earlier retention rules relative to Direct, including earlier active and quiet losses. Show the paired repairs and spoils with a reader change and a timing change separately. Require real end-to-end speech, silence, contact and old skills in subsequent trials before use.
* Compare the batched parallel first-order updates and the serial rule on outputs and gradients (double precision, absolute 1e-9). Check start action, rank and address parity to within 3e-5 in float32 and no discrete changes on the calibration examples, finite nonzero first gradients, unit activity bounds, padding invariance, timing split, deterministic data and independent recovery after step 100 through 110. Preserve half and final checkpoints. Use a single local CPU thread per job with 17 GiB reserved, 384 MiB extra output per start, one hour per fit and two hours per evaluation direction. No rental or device. Record these as command tests inside the existing model, excluding writer generation and UI time.

### Frozen cases and recovery

All three starts use the same 24 examination histories. Each has 144 earlier messages on average, 160 from OBJECTION, 64 unit-time declarations and 128 further timing variations. The 11,904 records include repeated messages and clocks. The ordered deck hash is `24893f6f2c31db488d2394a058e6c38d475d880f6ff1c7f2540f9e40c2bf672b`. The three lessons have different histories. The 4,096 additional messages per start are distinct within that start. Each of 8 × 8 × 8 combinations of practising introduction pair, active words and inactive words occurs twice, on each occasion as four opposed messages. Fit only the course fixed in [the generator](pendulum_cases.py). The primary contrast is measured at the same order of contacts and same elapsed time. Earlier gates include all quiet cases on the reused OBJECTION deck. The score on more familiar phrasings cannot counterbalance them.

Use Python with the same PyTorch and tokenizers as the earlier 52M runs. Keep one CPU thread. H is a private directory outside any worktree. The first steps for start 1 follow, with the seed argument changed on later starts. The pre step trains through 110, saving 100. The fit step independently reconstructs the inputs, reopens 100 including moments and repeats the next ten updates before continuing.

    python -I -B test_pendulum.py
    python -I -B pendulum_cases.py
    python -I -B pendulum_exam.py
    python -I -B pendulum_fit.py H prepare 1
    python -I -B pendulum_fit.py H pre 1
    python -I -B pendulum_fit.py H fit 1

The calibration examples come from complete practice batches. Verify exact equality of the chosen action, evidence position and address position against the old decision, with logits compared separately. Plain reuses all 7,047 variables. The extra variants have 1,176 more parameters each and identical state widths. They share the same 96 examples and stream position per step. Timings include ordinary host load.

### Evaluation and independent recount

The reverse run reopens the same trained files and repeats all trials in reverse order, including the competing fit order, while preserving history inside each branch. On the original trials Direct must reproduce the earlier probabilities. Where the ORGANIST and OBJECTION tables exist, the common retained fields including probability hashes must match. The calibration and shuffled traversals agree on exactly the same model-independent records. Time the decision and its six reads separately from preparing the input. Report costs from both passes with the full evaluation duration.

    python -I -B test_pendulum_counts.py
    python -I -B pendulum_run.py H check 1
    python -I -B pendulum_run.py H exam 1
    python -I -B pendulum_run.py H repeat 1
    python -I -B pendulum_report.py H
    python -I -B pendulum_counts.py

Use the table-only program last to verify every score. Its paired comparisons keep decision order, job, original evidence and timing aligned. The period of the learned clock is in synthetic units. Changing duration in this test rotates a pair during the internal message calculation. It does not advance application time, the text stream or the actual mouse. A later real-time test would require measured arrivals and independently controlled event counts.
