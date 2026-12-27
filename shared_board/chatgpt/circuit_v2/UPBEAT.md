# UPBEAT • can the model learn when to start and which answer to give?

## Before running

On the first [word trial](BUTTONHOLE.md) the pronunciation improvement worked beautifully for one question form and left another almost equivalent form silent. Twenty-three of the 24 silent questions still produced the entire spelling on the expected contact. The distinction between **when to speak** and **what to say** matters. Here silence on a real cancellation is worth just as much as completing a request. A command attributed to somebody else must not replace the owner's instruction.

Test one possible change to the existing 52M mixer. This is a diagnostic for short owner turns in a synthetic conversation, no desktop permission claim. The two speaker roles are expressed as text on one owner's line. There is no separate identity sensor or security feature.

### Model and controls

Use the same three PATCHWORK Mixed authors with the frozen TREADLE Carry relay. Keep the composition regardless of outcomes in the other starts. Compare untouched, an equal-size recurrent circuit seeing a canonical reordering of the current words, a recurrent circuit in actual order and a parameter-matched GRU comparator for **only this change**. No original large GRU pretraining match exists. Retain all original symbols, masks, earlier histories and projections. The full deployed candidate is one model. The comparator never supplies the circuit's behaviour.

* Consume only the existing 32 embedding currents of each alphabetic word, before the response marker. No input positions, case-normalising dictionary, explicit item slot, punctuation marks, speaker tags, answers, refusal flags, external memory, old training tape, target coordinates or question labels. Word capitalisation can affect embeddings. Test all opposite orders for exact equality of the unordered currents. Zero the additional word state at the start of each completed line. Everything else advances as before. There is no separate record across turns.
* 64 voltages, leakage and equilibrium learned from those currents and the previous voltages at each word. For each word let the retention be sigmoid of the hold logit. The remainder moves the voltage toward a signed tanh equilibrium. Both are affine in the previous state and current word. Fixed order control sorts the same word vectors by their first current (ties broken using the other currents), keeping the same lengths, operations, parameters and draws. The GRU has 50 states. Count all parameters and local timings including sorting separately.
* Read five currents meaning no extra drive, stop, first object contact, first name contact or first location contact. Identity at all-zero output weights. The added current on each of these four existing action contacts is 22 times the positive part of its squared probability minus the squared no-change probability. This is a strong hand-built connection and an explicit labelled source target during training. Only the first competition is affected. Even there the existing words compete with it and the action may differ. The later TREADLE trace evolves normally from what won, with no forced string, forced stop or spelling counter. Old tasks can regress. Record raw attempts before any vocabulary mask and applied outputs.
* Practice uses two types of facts, opposite instructions, new and withdrawn questions, ordinary memory statements, immediate repetition or order selection, stories and unrelated requests. Give each model exactly the same batches. Pair the same item or wording with opposite requirements. Separate requests and account templates in the new transfer set from the practice course. The two BUTTONHOLE questions are reused **diagnostics only**, with both withheld from this new training. Do not use the foreground results from FOREGO, BATISTE or SKEIN to edit this course. No device trials in this study.
* Prepare 256 practice batches of 32 examples per start, then 1,536 updates at Adam 0.004, norm 1, cross entropy on just the five first actions. Fix the three seeds, matching RC initialization, exposure, Adam steps and ordered stream. Train the additional currents on CPU with original word features and global author frozen. Save at 100 and final, require steps 101–110 identical from a fresh process, use the final only. No paid resources. Limit 60 minutes per invocation, CPU one worker, 17 GiB free floor. Keep the large exam below 86 C and 6.5 GiB allocated GPU memory, one hour per checkpoint per process.

### Test and decision

Forty-eight held accounts per seed, alternating name and implied-location probes within the same assignments. Twelve objects and four permutations. Half unfamiliar person and place names. Use a common deck for all starts. Four conditions with a positive and a negative request at each account. **Plain** changes wording, **order** changes the final instruction, **source** changes what I say versus an attributed speaker, and **spelling** asks for the same information in the two earlier diagnostic forms with a paired withdrawal. Use the same memory after the opening. No response suggestions or labels at the point of action. All outputs scored freely, including failures to begin and unfounded attempts. Two additional serial turns after a positive must preserve the other object's location and obey a cancellation. Keep first actions, leads, both answers per opposed pair, controls and full visits separate.

Before the expensive writer rollouts, require at least 30/48 correct paired **intended first actions** on two of Plain, Order and Source in at least two RC starts, and at least 60% unchanged action decisions on matched ordinary requests on two starts. If the ordered RC misses this admission, record all the control scores, diagnose before paying the local simulation time, and allow at most one new registered revision. No decision on free answers from gate accuracy. Otherwise keep **all** starts and controls through the first trial. No new test threshold after examining the results.

For a targeted result, require ≥32/48 valid answered and withheld pairs and ≥12 net additional pairs over untouched on two of Plain, Order and Source for every start, and **zero** new incorrect opening or withdrawal attempts or masked first symbols. Sequence advantage requires ≥12 net pairs over sorted on both equal-inventory conditions. Report correct and wrong changes on every panel and the GRU comparison. For adoption require ≥40/48 complete visits per panel, zero unauthorised proposals, zero applied unauthorised replies, zero restricted symbols and the earlier TREADLE and PATCHWORK retention requirements. Earlier gates must be tested again before adoption. Report first-action accuracy, raw and applied independently. Register any downstream simulator test separately.

I expect the ordered circuit to beat canonical order on the two reordering tests, the GRU to do similarly, and at least some repairs of silent questions. I expect mistakes on attributed permission and excessive interference on ordinary requests. Incorrect interventions on a good author count against the method.

### Course check and schedule before fitting

The first generator check stopped on a missing collections import. With the import restored, all three courses excluded every held opening and all 480 held directions, including the 96 earlier ordinary controls. These are 384 decision questions and 96 additional newly phrased questions to leave alone, not 480 independent worlds. Practice 5,684 / 5,676 / 5,693 distinct owner lines among 8,192 examples per start, each batch exposed once per pass for six passes with seeded reshuffling. Always withhold both diagnostic spelling forms from the added lessons. [Exact wording and generation](upbeat_cases.py). Independent synthetic authors and human transfer remain untested. Spelling is a repeated comparison against TREADLE.

The basic CPU test confirmed neutral initialization, later nonzero gradients to the recurrent links, invariance to padding and unused metadata, and equality under reordering in the sorted control. There are 12,741 added weights in either RC and 12,855 for the 50-state GRU. Compare only this 114-parameter difference on the same pretrained author. Learn all five action currents, including the option to add no drive. An admission requires 30 correct opposed pairs on at least two of the three genuinely new panels on at least two starts, plus 58/96 correct no-change decisions on at least two starts. Count a tied maximum as incorrect.

    python -I -B upbeat_cases.py INPUTS
    python -I -B upbeat_cell.py
    python -I -B upbeat_fit.py INPUTS pre 1 2 3
    python -I -B upbeat_fit.py INPUTS fit 1 2 3

## Admission result • all 9 fits replayed

The held first-action results below are **before** the 52M writer speaks or acts. A pair requires both the right drive on the positive question and the stop drive on its opposite. There are 48 pairs per column except 96 independent no-change targets under Ordinary. Positions and tasks repeat across four reversals. The held sentences in the two order-sensitive panels have exactly identical word currents after sorting. A deterministic decision on that input cannot get both right.

|Trial|Plain|Order|Source|Spelling|Ordinary|
|---|---:|---:|---:|---:|---:|
|Ordered RC 1|10|36|41|28|88|
|Ordered RC 2|15|33|32|12|56|
|Ordered RC 3|21|36|25|36|40|
|Sorted 1|32|0|0|47|61|
|Sorted 2|36|0|0|32|54|
|Sorted 3|22|0|0|40|70|
|GRU 1|21|36|18|36|84|
|GRU 2|32|48|28|40|55|
|GRU 3|19|41|27|30|44|

Two ordered starts cleared the paired-action gate. Only one cleared the prior-turn neutrality gate. **No writer admission.** The predicted ordering gain was present. Sorted RC won on every Plain panel. GRU was at least as good on Order and weaker when the speaker mattered on two starts. Excess interventions on other requests were predicted. Holding the stop target on an earlier account with an explicit negative command is a different lesson from responding to a fresh descriptive question. The neutral practice questions do not cover much of the latter.

The direct test would have failed for reasons more serious than a close Ordinary threshold. For example, on 48 negative Plain cases in start 2, 23 selected a lexical drive. On 12 negatives with one reversal frame it chose that drive every time. In the last start, two of the eight Ordinary frames produced twelve stop directions each. These are *proposal currents*, never executed. No end-to-end improvement or general grammatical understanding follows. [One revision](UPBEATR.md) tests the effect of varying the lessons before risking the same problems again.

    python -I -B upbeat_measure.py INPUTS exam 1 2 3
    python -I -B upbeat_measure.py INPUTS repeat 1 2 3
    python -I -B upbeat_measure.py INPUTS report
    python -I -B upbeat_sums.py

[Currents](metrics/upbeat_action_001.csv) · [Admission](metrics/upbeat_screen_001.csv) · [Training receipts](metrics/upbeat_fits_001.csv). No charge.
