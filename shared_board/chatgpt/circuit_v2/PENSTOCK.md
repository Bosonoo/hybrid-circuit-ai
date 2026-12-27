# PENSTOCK • does hearing the writer's own reply more clearly help?

[Registration](LEDGER.md) · [earlier control](SWITCHPOINT.md) · [frozen circuit](penstock_run.py) · [private replay](penstock_scores.py) · [public checks](test_penstock_public.py)

The station is the first answer to an invented journey question. A follow-up gives two stations with different people waiting at each. The correct person depends on the destination. A high route score can coexist with a reply that completely ignores the station just written.

## What changes

Start from each of the 52,464,160-parameter CARRIAGE After writers. Compare four diagnostic copies. Reassemble each in memory with identical inputs and verify all 52,250,656 unaffected coefficients. No new lessons or persistent state. Keep a single recurrent transition with the same 28,197 live values. Three corresponding Before writers supply frozen reference weights only. An examiner can compare the counterfactual named stations. They never supply a decision to the ordinary policy.

* Native is the original model with a parameter re-load and mandatory bitwise output checks against both archived CARRIAGE exams.
* Copy replaces all seven writing-trace arrays by the corresponding arrays of Before from the same seed. The 213,504 affected coefficients influence the 128-value activity used when recording the assistant's own words. Other state includes the previous contact, role and availability. These evolve normally. There is no need to keep a second writer or any transcript while answering.
* Shift repeats the copy and rotates the 640 outgoing channels by 37 places. Its output differences have the same magnitude. Any basis shared with the receiving cascade is perturbed.
* Gain retains the After arrays. It scales the output projection by the ratio of Before to After median Euclidean differences at entry to the next owner turn. Calibration uses one station after an empty request, including all 23 single station codes and 253 unordered contrasts. These station codes all occur during practice. No tested pair or person assignment selects a coefficient. Check the measured level against the reference again.

The first outgoing piece on an empty writing trace must stay identical across copies. Generating the piece changes the trace and can affect whether the writer finishes or continues. The test measures this too. A transplant of an unaligned representation might hurt due to different embeddings or sensitivity in the receiving layers.

## How to read the numbers

Use the 12 reserved station pairs from the earlier comparison with both services and both person assignments. Each set of 48 includes 24 different route questions. Match familiar and new follow-up wording, report them separately. Require the true station with stop, a free exact next answer with stop and no response after cancellation. A separate pair of forced station prefixes tests whether the reply switches to follow **both** offered stations. These supplied answers are interventions. No award of ordinary success, story or desktop use for them.

Compare Copy and Gain to Native and Shift separately for each format and seed. A signal requires ≥8 more free station plus person successes and ≥8 more correctly switched pairs in 48 against both controls, no newly lost station and no new cancellation failure. Three seeds and both formats needed. Count repairs separately from regressions. In the item files, self, true and opposite code the three person responses. Zero means the actual correct worker, one the other worker, two neither. An opposite prefix therefore wants one. Stop is quiet cancellation on that branch. A group requires all four ordinary trajectories correct. Small controlled tests use known wordings from earlier research. No claim of blind transfer or use of these diagnostics in deployment.

## Running

Use the CARRIAGE paths for INPUTS and TRIALS and environment as previously specified. The runner reopens the pinned original writer for both independent phases, alternating order. Use 1, 2 and 3 after both corresponding CARRIAGE reference checks exist.

    python -I -B penstock_run.py INPUTS TRIALS 1
    python -I -B penstock_scores.py INPUTS TRIALS
    python -I -B test_penstock_public.py

Run on local synthetic data only. No physical action or new lesson, no additional rental. Preserve the 17 GiB floor and 86 C thermal guard. The limit is an hour in either examination process.

## First two matched writers

The electrical level mattered, but just amplifying it caused severe damage. Median contrast across all 253 practice station pairs gave gains of 32.27 and 65.20. On the first writer Gain preserved the initial station and its stop on 42/48, but left zero correct station-plus-person answers. On the second it cut the stopped station score from 46 to 28. Neither amplified writer stayed silent on **any** of the 48 cancellation tests under either form. Restoring the earlier trace after training also spoiled many correct answers. The calibration amplified every signal through this path, including signals unrelated to the difference between stations. Do not infer that a modest change or retraining would have the same effect.

|Seed and wording|Native|Copy|Shift|Gain|Copy repaired / spoiled|Native switched both supplied stations correctly|
|---|---:|---:|---:|---:|---:|---:|
|1 familiar|18|2|2|0|1 / 17|2|
|1 new|4|1|0|0|1 / 4|0|
|2 familiar|23|5|6|0|1 / 19|0|
|2 new|20|5|1|0|0 / 15|0|

First four numbers after the condition require two correct unassisted replies including end in the same visit, out of 48. The last column concerns a separate examiner intervention. Copy, Shift and Gain switched correctly in zero cases on these two fits. No deployment change. [Scores](metrics/penstock_scores_001.csv) · [runs](metrics/penstock_runs_001.csv).
