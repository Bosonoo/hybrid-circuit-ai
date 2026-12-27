# DISTAFF • when does a purpose have to reach the writer?

## Question

An [object current](BOBBIN.md) helped keep the right item in the story. [Mere exposure](STORYFORK.md) rarely produced the right action on request. [CLAPPER](CLAPPER.md) showed that even the reworded problems often have useful word overlap. The first question is whether one additional current can carry evidence for the intended action and result before the first word. The second is whether it needs to last through the reply. This is not a study of remembering across a different visit yet.

## Registration before preparatory training

Use the same 52M architecture, ordinary active word sites, lesson text, practice split, target stories, masks, physical state and vocabulary as CANTICLE Linked. Keep each numerical start 1, 2 and 3. Treat the trials as repeated controlled development. No private prompts or external material.

* One supplementary current inside the existing response transition. Each active word contributes the prior 32 lexical features, seven surface features and 64 address signs. A 128-unit local projection and a scalar contact strength produce a weighted sum scaled by the square root of the number of words. Project it into 96 signed values with tanh and a learned release level. This is computed from the entire current line, with no delimiter for the extra clue, no object index and no stored text. It uses the existing body and address currents, **none** of the CLAPPER features or weights.
* Train these 25,826 new coefficients in isolation on the identical 512 cued story lessons, counting each practice pair once. The action and consequence appearing in each practice response supply a fixed distributed 96-sign teaching target. This is strong extra supervision equivalent to labelling the 36 incidents. Use the uncued stories and ordinary requests of the same lessons for negative release examples. Draw 16 cued examples, eight matched ordinary story requests with the cue omitted and eight other requests per update. Use draws with replacement, CPU, fixed 1,280 updates, Adam at 0.003, norm cap 1, early checkpoint at 100, require exact 101–110 and authenticate the final state. CE against the 36 training directions at cosine scale 12, plus 0.5 mean squared distance to signs on cued examples and one release BCE over all examples. No teacher, codebook, class probability or decoding in the acting path. Only the signed currents and release strength reach the projection. Both can be wrong.
* Check the ability to identify a problem **before** paying the cost of teaching writing. Predictions here use a privileged comparison with training directions at the examiner. Among the 36 distinct task combinations per cue and start, require ≥27 correct choices (including release ≥0.5) on Quote and ≥12 on Hint or Retold, and ≤3 releases among the 12 matched plain stems. Also require bit identity in the original writer before a nonzero projection, equality of input surface hashes, no padding leakage, and exact startup after reloading. If uninformative, stop before fitting the writer. Predict the diagnostic will pass on Quotation, at least two starts will struggle on Retold and an unrestricted conversation will sometimes trigger the wrong release. Count false releases on matched stem, cancellation and ordinary requests, separately. A release is a drive inside the writer. It supplies no permission.
* If informative, freeze this sensory transform for both variants and train a zero-initialised 96 to 640 projection with the other CANTICLE Linked training components. Added projection 61,440 coefficients for 52,692,637 overall, 4,726,939 adjusting during the 640 writing updates. Same sustained object drive in both, same initialisation, inputs, exposure, schedule, neutral start, hashes and tests. Add the bounded, gated new drive to the item drive and clip the sum to the original range. Pulse sends the new portion only at the first response marker. Held sends it throughout the answer. No isolated planner. The summed drive occupies the existing 640 response values. The new path remembers nothing across messages. Computation of both projections is matched. No change to previously learned global weights during evaluation.
* Use the same [CANTICLE](CANTICLE.md) and [STORYFORK](STORYFORK.md) case thresholds, the earlier legacy and short-reply controls, and the same 17 GiB, thermal, allocation and one-hour per-process limits. Require the old gates separately, no extra raw, applied or uninvited replies, at most 2/48 lost on each Familiar measure and 3/120 on each ordinary test versus Linked. For a narrower sustained-use effect require at least 12 additional complete three-way choices over **each** of Pulse and ordinary Linked and at least 24 net additional exact solutions per 144 over Pulse on the same panel and all three starts. Report repairs and damage. A Quote-only effect is evidence on copied problem descriptions. A Hint-only effect could reflect the taught vocabulary. The same test on Retold is the transfer requirement. Earlier lower bars are unchanged. Check the original over-all agreement and full event measurements alongside these comparisons.
* Predict fewer assignment errors than incident errors, Held better than Pulse on Quote in at least two starts, and that not every Retold panel will pass. A narrow educational benefit need not mean coherent or original writing. Compare with the same-sized matched Pulse control. No comparable pretrained 52M GRU exists here. The earlier 52M controls receiving fewer lessons cannot isolate the effect of the extra supervision. Keep all older results and failures. No rental, model scaling, live device, third-party data or external communication.

This is a study of the timing and usefulness of a trained current. More time alone, a lower training loss or a strong labelled readout earns no adoption. A discriminating intervention will be registered before examining any altered currents.

## Prerequisite • 1,116 inspected message contacts

[Preparation receipts](metrics/distaff_preparation_001.csv) · [Per-start measurements](metrics/distaff_sensitivity_001.csv) · [Decision check](metrics/distaff_admission_001.csv). Each fit used 1,280 × 32 practice messages, with replacement. Two ordinary turns per underlying lesson entered the negative pool. Step 100 restored exactly through 110 on all three starts. Altering padding or later evidence left the earlier signals unchanged in the development controls. The projection starts with zero effect. The fresh-process exam exactly reproduced all three sets of currents and choices in reverse batch order.

|Test (per start)|Closest learned direction right|Release ≥0.5|Both right|
|---|---|---|---|
|Quote, 36|36 / 36 / 36|36 / 36 / 36|36 / 36 / 36|
|Hint, 36|30 / 30 / 33|0 / 1 / 1|0 / 1 / 1|
|Retold, 36|19 / 18 / 18|32 / 30 / 31|16 / 15 / 14|
|Ordinary unextended story requests, 12|—|0 / 0 / 0|—|
|Withdrawn requests, 12|—|0 / 0 / 0|—|
|Ordinary mixed exchanges, 240|—|34 / 74 / 41|—|

All three met the narrow admission test. As predicted the longer retellings were difficult, and unrelated questions activated the new drive. The short hints show a sharper distinction between an informative direction and its level. An examiner can compare a 96-vector to the 36 practice targets. The actual circuit cannot. It receives a continuous amplitude. The value 0.5 is for reporting only. A tiny signal is not necessarily ineffective. This is neither a language nor a safety pass. The initial story requests are collapsed to 12 distinct stems in each run. The 240 ordinary requests include repeated social prompts.

    python -I -B distaff_cell.py
    python -I -B distaff_prepare.py INPUTS check 1 2 3
    python -I -B distaff_prepare.py INPUTS pre 1 2 3
    python -I -B distaff_prepare.py INPUTS fit 1 2 3
    python -I -B distaff_sense.py INPUTS exam 1 2 3
    python -I -B distaff_sense.py INPUTS repeat 1 2 3
    python -I -B distaff_sense.py INPUTS report
    python -I -B distaff_sense.py verify
