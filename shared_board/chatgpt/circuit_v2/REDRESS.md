# REDRESS • what a bounded corrective write would require

The incoming owner message, time, earlier drives and learning rates stay where they are. This is an algebra check ahead of the proposed study in [comparisons](COMPARISONS_26.md). No changes to existing weights or the shipping transition.

## A counterexample

Use two rows with one value each, initially +0.98 and −0.98. The key has entries 1/√2 and 1/√2, so the old prediction is zero. With retention 0.98, update 0.5, value 0.95 the first row reaches 0.98² + 0.5 × 0.95 / √2 = **1.29628**. The second rail in (1 ± M)/2 would be negative. Unit key norm alone does not keep the rail limit. This calculation concerns the proposed equation. It says nothing about the utility of the whole family of updates.

## One bounded variation

Use the actual RIVET key k and allowed rates r at a single contact. Write q = k / max(1, ‖k‖₁), hᵢ = 1 − rᵢ|kᵢ| and bᵢ = rᵢ kᵢ / (1 + Σⱼ≠ᵢ |qⱼ|). The candidate is

    M′ᵢ = hᵢ Mᵢ + bᵢ (v − Σⱼ≠ᵢ qⱼ Mⱼ).

For each row the absolute coefficients on the old values and bounded input sum to hᵢ + |bᵢ|(1 + Σⱼ≠ᵢ |qⱼ|) = 1. The algebraic bound follows by the triangle inequality. Diagonal retention is the existing rule. Cross-row predictions can inhibit or excite. The same formula is a diagonal term plus a rank-one correction. This is a modification of the proposed rule, including normalisation, row-dependent rates and extra protection. A coefficient discount can help or hurt even if the correction itself does nothing. Hence the attenuation-only comparison. Proving boundedness does not prove that the change will improve learning.

The user-content gate remains essential. With all r zero, the memory holds. Reset clears the state. Unknown ownership does not authorise a write. The unchanged baseline and the attenuation-only formula remain diagonal. The corrected one has a full row interaction. Composing adjacent affine maps still gives (A₂A₁, A₂B₁ + B₂), but each factor now spans 32 rows. The implementation recursively composes adjacent pairs and fills intermediate states on the way back. No promise of equal wall time. The cost of the actual writer and numeric precision must be measured separately.

## Verification

See [source](redress_cell.py) · [cases](test_redress_algebra.py) · [measurements](metrics/redress_algebra_001.csv). Run in the study directory with CPU torch. Use the write argument to regenerate the aggregate ahead of independent replay.

    python -I -B test_redress_algebra.py write
    python -I -B test_redress_algebra.py

Three seeds × (17 scalar, 32 full-width and 65 full-width contacts) × three rules. Test 3 independent streams per tensor, nearly saturated starts, reversed keys, near-zero and one-row keys, resets and quiet holds. Check outputs and gradients through the entire history against a separate serial expression. Compare an uninterrupted calculation with two chunks. In float64, 27 cases passed. Maximum forward difference 1.34 × 10⁻¹⁵, derivative 4.27 × 10⁻¹⁴, across a split 8.33 × 10⁻¹⁶ rounded up. No claim about a learned answer or cold process restart from this numerical test.

## Frozen diagnostic, registered 26 December

The [intervention](redress_frozen.py) reuses SWATCHBOOK, the original eligible vocabulary and the same 192 generated histories with two arrangements, both choice orders, two phrasings and immediate versus delayed questions. At each saved state five independent questions concern the speaker, the two named people and the two positions. A paired success requires naming the correct colour for **both people** in unaided replies on the same state. The denominator is 384 per writer, with the same underlying 24 pairs repeated. The 306/384 question collision refers to the end of BLUELIFT at 28,671. An initial source identification error selected the earlier instruction-following seed 1 at 1,000 with 225/384 instead. Keep both scores and do not count them as separate replications. The separate three OPEN parents are the decision group. An intervention in a frozen model can expose reliance on a particular pathway but does not decide what another fit could learn.

* Native, attenuated and corrected enter at the beginning of the history. The last two can also change the early responses. Only corrected subtracts the cross-row prediction. Keep the original numerical reading and the other banks. The examiner is the only source of the condition switch. No test label or candidate answer enters a transition.
* All other comparisons fork the exact same native state after the writer has answered, or answered a distraction. Hold blocks subsequent owner deposits into the RIVET array. The role voltage, other memory, activations, attention and the writer's own responses continue. No RIVET zeroes just the contribution before the normalized read, preserving ordinary writes. No rolling suppresses that other contribution at Refrain.read. Neither suppresses both. These ablations continue throughout the answer. The resulting trajectory can change which later writes occur. A sham selects the same original new array through the hold selection path. Its state digests and answer tokens must equal native. Reversing case and question order in a new process must reproduce the record.
* An immediate candidate effect requires corrected to add ≥39 complete pairs out of 384 over **each** of native and attenuation on every OPEN writer and no net loss for any wording or delay. The original colour and visit thresholds still stand. Fewer same-colour replies may just mean more irrelevant answers. Report swapped, other, unfinished, repaired and spoiled pairs. Preserve language and action tests as later requirements. No budget for a new paid run in this diagnostic.

    PY -I -B test_redress_frozen.py
    PY -I -B redress_frozen.py INPUTS TRIALS 1/instruction_following exam
    PY -I -B redress_frozen.py INPUTS TRIALS 1/instruction_following repeat
    PY -I -B redress_frozen.py INPUTS TRIALS 1/parent exam
    PY -I -B redress_frozen.py INPUTS TRIALS 1/parent repeat
    PY -I -B redress_scores.py INPUTS TRIALS
    PY -I -B test_redress_public.py

## Results from both replay orders

[Runs](metrics/redress_runs_001.csv) · [all conditions](metrics/redress_scores_001.csv) · [each wording and delay](metrics/redress_panels_001.csv). Each score requires two exact colour replies including stop from the same earlier history. Each column covers the same 384 comparisons. Repairs and losses compare corrected to native.

|Frozen writer|Native|Attenuated|Corrected|Repaired|Lost|Hold|No RIVET|No rolling|Neither|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|OPEN 1|22|19|24|11|9|20|1|23|0|
|OPEN 2|0|0|0|0|0|0|0|0|0|
|OPEN 3|10|11|13|9|6|10|1|10|1|
|Earlier instruction 1|7|5|5|4|6|6|0|4|0|
|Final BLUELIFT 1|6|5|3|3|6|5|0|6|0|

No registered gain. A few more pairs on two OPENs fell well short of 39 and the original model behind the 306 collisions actually lost three. Suppressing the existing RIVET contribution during the questions took correct individual answers from 359/357/371 to 87/55/216 of 768 across OPEN. On final BLUELIFT this reduced individual answers from 334 to 125. It also produced fewer colour collisions, 116 versus 306, because missing responses rose. Suppressing the rolling contribution changed little on this test. Changing the equation in a frozen writer does not test learning from scratch with that equation. [TURNGLASS](TURNGLASS.md) also shows that which wrong answer wins varies across the writers. No basis for increasing the number of rows from this experiment alone.

Run parents 2 and 3 the same way. The CPU [switch check](test_redress_frozen.py) covers native updates, longitudinal hold, contribution suppression, sham, independent row rule and bounds for 12 simultaneous streams on each of three random initialisations. Worst difference from independent float32 serial algebra was 1.20 × 10⁻⁷ rounded up. The [table replay](test_redress_public.py) reconstructs every count from a coded string per condition. After x, three binary successes identify greeting, own name and interruption (1 when absent). The next five digits in question order record the speaker's colour (0), the other person's colour (1), neither (2) or failure to finish (3). A missing or longer answer cannot earn credit by merely containing a colour.

For the later writer use the same runner with the [archived BLUELIFT input loader](redress_final.py). The original checkpoint and exact response traces are both checked. The stand-alone public audit tests the original known-colour collision totals on both writers.

    PY -I -B redress_final.py INPUTS TRIALS exam
    PY -I -B redress_final.py INPUTS TRIALS repeat
    PY -I -B redress_scores.py INPUTS TRIALS
    PY -I -B test_redress_public.py
