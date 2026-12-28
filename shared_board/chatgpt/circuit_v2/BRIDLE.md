# BRIDLE • learn when the additional read applies

Registered after [HASP](HASP.md) and before the first fit. The paired comparison helped the product of past and current evidence choose one of two options. A withdrawal after that decision almost always failed. Can the circuit preserve the useful new reading without changing the old responses elsewhere?

## One additional electrical state

Freeze Full and the corresponding Paired Bind update, including all read projections. On every available piece with the existing 128-dimensional contact x, let one scalar z evolve by z′ = h z + wᵀx. Hold on silence and discharge the previous activity on a reset. Multiply **only** the paired additive read correction by min(1, 2σ(z′ + b)). Identical to the previous paired model at zero w and b. One live scalar and 129 adjustable weights. No prompt metadata, list length, word-position labels, branch flags or explicit targets in the transition. This can only return towards the original read. It cannot repair a bad original decision where both candidates agree.

## Predeclared comparisons

* Reuse all 5,760 practice rows, identical batches in the same order. Only during practice mark the 1,536 positive choice lessons as applicable. All other lessons including the 128 direct cancellations are negative. No training case with a later interruption of a completed choice. Unweighted BCE on z + b, 1,440 updates, Adam .01, norm cap 1. Compare Quick (h = .80) to Long (.96). For each use a control with the same fixed random permutation of applicability across lessons, seeded by 2819421 + i for starts i = 1, 2, 3. Samples, count, memory, exposure, loss and optimizer otherwise identical. These labels give extra information at practice. They are not inferred from a sense of uncertainty. Compare with the replayed no-gate parent separately.
* Check initial identity, gradients, no interference with storage, hold/reset and lack of future leakage. Resume at 100. Require ten updates exact. Require the earlier PIVOT serial checks and exact fresh process replay in reversed batch order. Record all 3,096 examples per arm on each start and changes on the exact same groups. Count both unwanted influences and missed choices.
* Target per start and decay against the paired no-gate parent is at least 12 more quiet groups, at least 46 of 48 both for Quiet and Cancelled, no more than two fewer groups on Both, After, Delay, Same or Switch. Also require ≥6 more Revised groups and ≥6 more Both groups than the corresponding shuffled control. Report Full retention and original absolute gates without relaxing them. All starts must pass the same decay. No gate can permit a physical device. No new hand or writing claim. If a gate overlooks earlier ambiguous or withdrawn requests, measure that before adding any joint training.

One hour per stage per start, ≤1 GiB storage, 17 GiB remaining, local CPU only. Same HOME and ROOT as HASP.

```
python -I -B test_bridle.py
python -I -B bridle_fit.py HOME ROOT check 1 2 3
python -I -B bridle_fit.py HOME ROOT pre 1 2 3
python -I -B bridle_fit.py HOME ROOT fit 1 2 3
python -I -B bridle_run.py HOME ROOT exam 1 2 3
python -I -B bridle_run.py HOME ROOT repeat 1 2 3
python -I -B bridle_report.py HOME ROOT grade 1 2 3
python -I -B bridle_counts.py
```

## Results • selective success, no promotion

All 12 fits reproduced 101–110 after the step-100 restart. All 37,152 final observations reproduced in a separate process with reversed batch order. The first restore attempt stopped before evaluation. The training program’s optional `load` rebuilt a state dictionary as a plain dict. The fingerprint includes the mapping type, while torch saved an OrderedDict. The exam and report now use `bridle_run.restore`, which restores the correct type and additionally compares all four inherited tensors at 100 and 1,440 against the original HASP fingerprint. No retraining, skipped hash, approximation or change to the registered tests.

All figures below count whole groups out of 48 with the same subjects reused across the panels. Revised includes the initial decision, agreement, reversal and cancellation, all four variations of each. Both is a separate 16-way conjunction on two sets of held wording and their reversals.

|Read|Both|After an extra withdrawal (Quiet)|Revised|Direct cancellation|
|---|---|---|---|---|
|Paired, unmodified|41 / 23 / 13|0 / 0 / 10|0 / 0 / 9|16 / 10 / 31|
|Quick|41 / 23 / 13|48 / 48 / 48|30 / 44 / 33|47 / 48 / 47|
|Quick shuffled|10 / 15 / 2|2 / 14 / 22|2 / 14 / 16|28 / 31 / 38|
|Long|41 / 23 / 13|35 / 12 / 41|21 / 12 / 32|47 / 46 / 47|

Quick met the **relative** test on every start. Long did not. The short time constant helps select *when* the correction applies. In Quick, every one of the 192 Quiet contacts per start gave the added read ≤5% gain, while all corresponding Same and Switch contacts had full gain. The later decision can overrule an earlier one without changing the stored values. This compares two fixed decay rates and extra practice labels. It does not establish a general model of intent.

The absolute gate failed on all starts. Start 2 missed the 24/48 Both criterion by one group. Start 3 scored only 18/48 Delay and lost one net group on After relative to the original Full. Check individual spoils even when net change is positive. Its 8 repairs and 4 losses on Switch matter. All three are still weak on earlier requests, including those that express a change without using ordinals. Earlier withdrawal remains 18/0/24 of 24. No device events, spoken refusals or story outcomes are measured. These are development results. [Earlier vs new](metrics/bridle_gate_001.csv) · [relative and absolute tests](metrics/bridle_compare_001.csv) · [repairs and losses](metrics/bridle_changes_001.csv) · [gate level in millionths](metrics/bridle_permission_001.csv) · [replay and timing](metrics/bridle_runs_001.csv).

[BASCULE](BASCULE.md) tests what the same stores allow before changing how they write.
