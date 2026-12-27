# FOOTBRIDGE • one supervised connection from the last reply

[Registration and numerical limits](LEDGER.md) • 26 December at 20.48 and 20.53 UTC. All tests here are simulated text dialogue. No page, OCR, fresh evidence, assistant transcript or teacher is available during ordinary inference. No real device outputs.

## What this can tell us

On [MILEPOST](MILEPOST.md) Named 1 the model gave 269 correct second answers out of 270 when the experimenter provided the stop it had reached. Only four when asked “From there on …?” [INKVEIL](INKVEIL.md) shows that an internal signal after the first answer distinguishes all the stations. This leaves open whether a change to *how* that activity reaches the next question can be useful. If it helps, the outstanding challenge is to learn which reference to resolve, how and when, without a dictionary lesson.

## Teacher and controls

[Training code](footbridge_fit.py) changes 24,608 existing numbers on each Named writer. The full writer still has 52,464,160 coefficients and 28,197 state values. The teacher marks the changed token in four paired practice wordings and supplies its equivalents for the alphabet of 23 single-letter station names. Teaching sees each isolated single-letter reply, the embeddings and the existing writer's Pen activity. There is no supervision of the second destination or any test trajectory. This is strong privileged supervision. The trained contact is very specific. Treat a success as an upper-bound diagnostic on this spelling, even when the testing journeys are all new.

1. Run the original verified writer on the isolated letters. Keep the 23 × 128 responses U from its own writing activity. They stay fixed during reading. Greedily choose 23 independent columns by maximum residual norm and then the highest remaining nine by variance.
2. Refit 32 existing attention rows to recognise the changed contact against the whole vocabulary from the ordinary front projection. The initial direction uses the negative covariance with ridge 0.001. Project the worst violated constraint up to 2,048 times. Normalise the separating direction and bias to give a positive 12 and negative values at or below −12. Verify the bounded gates in the actual 32-bit model. This is a single shared learned detector. It receives no explicit word flag at inference.
3. Let E be the scaled input embedding. Least squares fits 32 of the existing send columns so that twice the selected U columns produce E(space plus station) − E(space plus “there”). Factor two comes from the positive gate. Use the same separator and columns for a cyclically wrong assignment and for the mean of all targets. The other 96 columns and the entire remaining model stay fixed. Removing the old 32 columns' contributions may itself affect behaviour. That cost is common to the three fitted arms.
4. [Inference](footbridge.py) is the original forward transition. The experiment changes which Pen currents it can send. The request and other paths still see the real words. The generated answer must end in stop and ties fail. In separate investigator branches only, transfer 128 values between opposing histories without changing any other state. A switch passes for a pair when both actual trajectories were correct through both legs and both second answers follow the other writer history after exchange. No swapped answer counts as ordinary success.

## Comparison

Use the same 135 pairs of earlier follow-ups. Retain both “there” and “that stop”. Require at least 216 correct second answers, 108 pairs fully right and 100 pairs switching correctly, at least 54 more complete pairs than every control and at most three lost explicit answers. Also keep the 39 other pairs under each of three requests. Require at least 32 of those to preserve both destinations, report them in order, and obey silence. Retain both the earlier [CARRIAGE](CARRIAGE.md) formats, all nine question forms, 192 old visits, all older story and language checks. Keep the original visit, conversation and retention gates for any integrated claim. No claim before all three seeds. These are repeated measurements within seeds.

## Replay

Use the isolated V2 environment, local accelerator, deterministic settings, one CPU math thread and the original MILEPOST Named materials. Set CIRCUIT_V2_HOME to the absolute output folder represented by TRIALS. The optional MIDLINE_COPY is a separately verified byte duplicate of the trained base. “smoke” builds the small weight changes and conducts two encounter tests. “full” reloads them and runs the wider battery twice in different orders. Repeat with 2 and 3. No public checkpoint, generated conversations or private paths.

```
python -I -B footbridge_fit.py
python -I -B test_footbridge_public.py check
python -I -B footbridge.py INPUTS TRIALS 1 smoke mapped rotated average
python -I -B footbridge.py INPUTS TRIALS 1 full mapped rotated average
python -I -B footbridge_scores.py INPUTS TRIALS
python -I -B test_footbridge_public.py
```

The [recount](test_footbridge_public.py) uses the compact records and the corresponding MILEPOST Named baseline tables. The full runs table retains inherited training fields for that parent and lists the actual adapted coefficients under adapted. The columns parent and named distinguish the 32,000-step WAYFARER ancestor and its MILEPOST child. The signed controls and same-visit exams use the same adapted coefficients throughout. The ordinary vocabulary validity mask remains and raw proposals are retained separately by the earlier tests.

## First smoke result • 26 December at 21.24 UTC

|One writer reloaded twice|Original|Mean|Rotated|Taught|
|---|---:|---:|---:|---:|
|“There” second right /270|4|12|0|252|
|Pairs fully right /135|0|0|0|117|
|Also switch both after exchange /135|unmeasured|0|0|115|
|“That stop” second right /270|10|12|12|12|
|Explicit second right /270|269|270|270|270|

[Primary results](metrics/footbridge_access_001.csv) · [paired losses](metrics/footbridge_deltas_001.csv) · [condition and precision](metrics/footbridge_fits_001.csv). All three changes kept the first answer right on every case. On “there”, the calibration fixed 248 answers and spoiled none versus the unchanged writer. On “that stop” it fixed four and broke two for a net two. Not one pair passed under that wording. The second answer followed the other history on 253 individual exchanges with “there”. The stricter switching criterion counts only opposite pairs with **both ordinary trajectories already right**. Each independent pass used 1,690 ticks. This is a narrowly activated reference. It deliberately does not read arbitrary language.

The maximum fitted coefficient was about 7,044 with a singular value condition number of about 117,082. The measured embedding error in the calibrated channel was below 0.00066 for the mapped writer. These numbers clear the stated numerical limit while leaving a serious fragility risk. The same linear map could send large, irrelevant signals after a different utterance. Treat this as a mechanism diagnostic only.

## First full examination • 26 December, 21.56 UTC

All six independent evaluations passed their paired replay checks. The calibrated writer got 252/270 continuations right on “there”. The alternative wording gave 12. After an interruption it got 93/270. Of those, 88 also did what the intervening request asked and kept quiet. Those 88 give 23 perfect pairs of 135. Mean and rotated controls got 11 and 9 continuations after interruption respectively with no complete pairs. The immediate “there” result is real but specific to the expression and fragile to intervening activity.

On [78 additional histories](metrics/footbridge_new_001.csv) the first answers stayed correct. The fitted map gave 68 correct second stops, with 30/39 pairs of complete paths in the familiar form. The controls gave zero. Both new forms also gave zero for the fitted map. It returned both places in order on **zero** of the 78 familiar-form sentence requests, despite stopping 77 times. No combined report and cancellation pair passed. The nine short route and rephrasing tests, worker handoff and ordinary visits are retained in the [scores](metrics/footbridge_transfer_001.csv) and [writer table](metrics/footbridge_writers_001.csv). Each fit completed zero of the 192 old visits and gave 36 unwanted replies. No integrated gain. Remaining starts pending.
