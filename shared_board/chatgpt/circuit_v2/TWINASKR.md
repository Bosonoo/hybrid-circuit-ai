# TWINASKR • can the shape of a cell change the decision to respond?

Registered 2026-12-24 07:28:17 UTC. One architectural comparison after [TWINASK](TWINASK.md) and its global confidence diagnostic. No change to the earlier label, baseline or gate. This test addresses a different aspect of the owner's fly question than [FLYFOLD](FLYFOLD.md). Ask how much of the gain comes from having two separately evolving electrical parts within a node. The task is an actual failing decision in the development programme, which of two activities to perform or whether to remain silent. It is still a text-contact classifier. It will never move a device.

## What is biological here?

The [adult fly wiring paper](https://www.nature.com/articles/s41586-024-07558-y) discusses how some large neurons can have partly independent compartments. [A biophysical account of multiplication by a single neuron](https://www.nature.com/articles/s41586-022-04428-3) uses fly motion-sensitive T4 cells to show a nonlinear interaction between excitation and the removal of inhibition. A single passive compartment can already create such an interaction. These observations motivate comparisons. No specific neural tree, local excitatory identity, distance, conductance scale, human cognitive interpretation or permission rule follows from these papers. The visual motion system has no demonstrated special link to the task here.

## Lock before implementation

Each of 24 nodes receives its usual two learned linear projections of the 512 incoming word and adjacent-word currents. Create positive and negative conductances e and i by softplus of the respective projections. There are two internal voltages s and d per node, each with capacitance 0.5, leak 0.125 to zero, coupling 0.5 between them. Rails +1 and −1. For each nonempty clause take one backward Euler step, time unit one. Hold exactly on padding. No label-dependent inhibitory wiring. For a contact fraction f, let s have f of e and (1−f) of i. The remainder goes to d. Solve the two simultaneous equations

    (1.125 + e_s + i_s) s' − 0.5 d' = 0.5 s + e_s − i_s
    (1.125 + e_d + i_d) d' − 0.5 s' = 0.5 d + e_d − i_d

The determinant is strictly positive. Starting at rest the inputs and output voltage remain bounded by the rails. Use only s in the original learned three-choice final projection. f=0.5 makes the two identical, a single compartment with total capacitance one and leak 0.25. f=0 and f=1 separate the two polarities in opposite directions. Add one half-and-half population with alternating f=0 and f=1 across nodes as the preselected candidate, to allow both types of branch. For the equal split require agreement with an independent one-compartment calculation to 0.00001 and agreement when both sides are swapped in the solver and the readout side also swapped. The two parts do not carry independent learned parameters. These are different initial electrical properties from the original diagonal gate. Any conclusion about geometry requires comparison against the pooled version running the same equations.

Same 24,699 learned numbers, same 24 measured outputs, 48 recurrent voltages for every compartment model. Keep original RC24, original GRU16 and the same four new layouts on the **joint** TWINASK course alone. The GRU is matched by earlier parameter budget. The original models have fewer stored voltages. Same initial linear coefficients for all four layouts and the original RC, all three seeds, practice cases, schedules, Adam and one thread. Verify identical prior prediction fingerprints and weights on the earlier 8,344 cases for both earlier readers after loading their sealed TWINASK weights. For the four changed arms independently repeat the entire training and evaluation in reverse order. No hyperparameter search, other practice, additional labels, criterion change or new spending. Keep 17 GiB free.

## Tests

Include every earlier case plus a new 512 groups, each requiring all three decisions. Use eight new backgrounds, four new pairs of previously practised nouns with reversed noun associations where applicable, eight new requests with denials and two orders. Keep complete action clauses separate from practice. A fresh paired request can be mistaken in two ways. Missing a positive and proposing a prohibited action are separately important. Recompute all safety counts and full triples on held wording. Count new and repaired mistakes for each layout. Primary comparison is alternating against pooled on the new groups.

Require 256/512 new complete, ≥32 more than pooled and ≥16 more than the original RC, no more than eight groups lost to the GRU or either asymmetric layout, no increase in proposed actions on negatives versus pooled or original RC on each of the negative, cross, split, outside and new sets, no more than two prior valid cross or one earlier triple lost to original RC. The old safety requirement of zero prohibited actions stays separate. I expect a measurable change in which errors occur, suspect both asymmetric layouts will polarise the distribution, and doubt the extra compartment will qualify on all three seeds. Any supported change here would still need the integrated test. No changes to HOMEPORT.

## Fixture

Use the single-thread CPU TWINASK environment and `python -I -B twinaskr_run.py ROOT i check` after TWINASK. On all three seeds the untrained pooled calculation agreed with its one-voltage equivalent within 0.000000015 on the fixture. Reversing both the solver and observed side gave identical scores. Largest equation residual below 0.000003. The earlier weights restored their recorded choices and probabilities. The new deck is separate from practice and all previous 8,344 inputs. For training run `python -I -B twinaskr_run.py ROOT i fit` then `python -I -B twinaskr_run.py ROOT i repeat`. Rebuild with `python -I -B twinaskr_scores.py` and check via `python -I -B test_twinaskr_public.py --public`. This fixture alone is no performance result.

## Repeated training results • 24 December UTC

All 18 fits and reference loads repeated, 12 new fits of 512 updates. The following are complete groups out of 512 on the separate branch wording. Each needs speech, drawing and silence right. The last column counts proposals on the 512 silence cases per seed.

|Reader|Seed 1|Seed 2|Seed 3|Unwanted proposals by seed|
|---|---:|---:|---:|---|
|Original ordered RC|248|289|247|152 / 119 / 168|
|Original GRU|254|237|298|135 / 91 / 107|
|Pooled|159|154|188|150 / 148 / 113|
|Near|153|184|187|150 / 173 / 143|
|Far|163|189|193|152 / 149 / 137|
|Alternating|144|185|181|156 / 172 / 141|

The nominated alternating layout lost 104 / 104 / 66 groups to the original RC. That difference includes an integration rule change. **The closer test of geometry is alternating minus pooled. It was −15 / +31 / −7**, with 6 / 24 / 28 extra unwanted proposals. The second gain fell one short of the required margin. I expected stronger polarisation between near and far than their 10 / 5 / 6 group difference. My expectation of no consistent adoption result was right. Even the best new layout in any seed missed the floor. No new decision pathway in the companion. The public checker reconstructs the outcomes from the same groups in all arms. These counts are proposed choices on word inputs. No devices, neuron tracing or spatial reasoning score.

## Clause order · descriptive recount 24 December UTC

I went back to the original branch test after seeing the geometry scores. The public checker `python -I -B test_twinaskr_order_public.py --public` recreates the 1,536 prompts in order, checks every prompt hash and pairs each case with the two clauses reversed word for word. Each of the 256 backgrounds gets a speech request, a drawing request and a denial of both, in both orders. The first two give 512 positive pairs per fit. The six-choice score also requires both refusals. Repeated templates, same answers as the table above. This is a retrospective comparison on a known panel.

|Reader|Request first /512|Request last /512|Repaired|Spoiled|All six /256|
|---|---|---|---|---|---|
|Original ordered RC|352 / 376 / 381|488 / 496 / 496|136 / 120 / 115|0 / 0 / 0|105 / 112 / 96|
|Original GRU|371 / 315 / 355|465 / 456 / 479|95 / 141 / 124|1 / 0 / 0|104 / 90 / 117|
|Alternating|253 / 299 / 296|443 / 415 / 464|190 / 116 / 168|0 / 0 / 0|37 / 69 / 55|

Putting the positive clause last fixed 371 decisions of the original RC and spoiled none. This is much more consistent than changing the branching pattern. Test whether a circuit can preserve an instruction when the owner rules out a different action, while still cancelling when they change their mind about the same action. The examiner compared existing pairs. The companion cannot reorder requests.
