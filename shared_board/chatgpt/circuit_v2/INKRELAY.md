# INKRELAY | What can the last written station make the writer say next?

## Prospective extension, 31 December 2026 UTC

This is an evaluation of the V2.5 route writer. This plan is fixed before new model evaluations. First finish the missing replications of [MILEPOST](MILEPOST.md), [CABSHIFT](CABSHIFT.md) and [INKVEIL](INKVEIL.md) under their own designs. The [starting record](https://github.com/Bosonoo/hybrid-circuit-ai/commit/ca7334b0ced69979591970c83a68ef9cc8360cab) has MILEPOST starts 1 and 2, and CABSHIFT and INKVEIL start 1. The latter two are missing on start 2 even though its MILEPOST questions are known. Start 3 has no MILEPOST endpoint yet. All six fitted endpoints enter if recovered. Do not replace any failed start or silently lower a threshold. Keep incomplete cohorts separate. This plan does not rerun the archived parent courses or change the older criteria. Tests of the existing scorer, parent files and course hashes are preparation.

### Motivation and attribution

In Implied start 1, separate explicit second questions gave 267/270 correct destinations with stop, falling to 7 in context and recovering to 252 on suppressing 128 stored numbers. Its 23 isolated station traces were all different. Implied start 2 scored 270, then zero on the first two measurements. Exchanging only two opposite answers is a weak test of what all possible single-station traces can do. Even perfect identification of those 23 traces by an examiner need not give the frozen circuit useful control over the next answer.

Earlier work addresses self-conditioning, causal state interchange, task interference and the gap between information and use. In particular see [Huang et al.](https://arxiv.org/abs/2602.24287), [Li et al.](https://arxiv.org/abs/2609.05882), [Armstrong](https://arxiv.org/abs/2611.03198), [Geiger et al.](https://proceedings.mlr.press/v162/geiger22a.html) and [Ding et al.](https://aclanthology.org/2026.findings-emnlp.846/). Our question concerns an answer-independent component of an explicit recurrent writing trace, exhaustive intervention on the natural letter alphabet and an exact ceiling on recoding it. We make no priority claim for the matching algorithm, the image size of a deterministic function, or the observation that past replies can interfere.

## What is held fixed?

Use the 52,464,160-parameter Named and Implied endpoints of MILEPOST for each of starts 1–3. The two lessons per start use exactly the same targets and schedules. They differ in a single input token at each of 4,096 teaching locations. Named supplies the origin in a follow-up question. Implied instead asks about “there”. Same original 270 histories and same 135 matched pairs from [ONWARD](onward.py). These are synthetic, overlapping and repeated across all fits. A second journey need not be unique. Report the number of distinct inputs and histories. No adaptation, rating, tool call, actuation or teacher during an ordinary trial.

Let h be the exact state after the writer's first response, including any erroneous reply. Let s be the second service and a the true intermediate station. In the 23 by 23 cyclic table, the destination f(d,s) is a permutation of origin d for each fixed s. Compute the 23 contact vectors x(d) by the exact blank-message, single-station calibration in INKVEIL and their equally weighted mean m. These are values of the 128-place self-writing field. Other entries of h remain fixed on every live trial. The calibrated alphabet does not include arbitrary voltage patterns or silent, longer or multiword replies. Check the exact contact for every observed valid first response against its isolated counterpart. The apparatus can give a diagnostic counterfactual input, never an additional input to an autonomous visit.

## Complete experiments

Cross every h with every d from 0 to 22 and each of the following seven frozen interventions. Letters mean station codes A through W. Each service uses its original lower-case code. The owner question is the same except for the origin. No expected destination is passed in. No next utterance is forced.

| Label | Question | Stored 128 values at entry |
|---|---|---|
| Trace | From there on s? | x(d) |
| Half | From there on s? | x(d)/2 |
| Center | From there on s? | (x(d) − m)/2 |
| Text | From D on s? | unchanged live values |
| Clear | From D on s? | zero |
| Cold | From D on s? | reset the entire state as in the separate-question condition |
| Conflict | From A on s? | x(d), with A the actual intermediate place a fixed across d |

D and A are placeholders above. “From there” uses exactly the tokens of the earlier trial. All variants use the same frozen question and response ports. Cold includes the normal boundary. For Conflict the target is f(a,s), otherwise it is f(d,s). Thus Conflict measures sensitivity with a fixed visible origin, while the other six measure a possible correspondence between a purported station and the answer. Report all 6,210 trials per intervention and fit. Separate the numbers on practice, monitoring and reserved route cells in the full alphabet sweep. The original ONWARD second journeys were reserved. Sampling all d changes that composition.

Score a valid response only with a unique permitted first choice of a station and a unique permitted second choice of stop, gap strictly above 0.000001 for both. Preserve the ONWARD priority for ties, early stop and other errors. Save the first unmasked proposal and tie separately. Check natural, true and other-letter cases against their public and private controls wherever the input tensors coincide. Verify unchanged earlier state, vocabulary mask, parameter fingerprint and all original counterfactual prompts. Reverse block order, intervention order and letter order in a separate process. Require bit-identical symbolic tapes across runs. Release only synthetic numerical outcomes and hashes.

## Decision measures

Write F_h(d) for the resulting stopped station or a failure category. The direct sum C counts all valid F_h(d)=f(d,s). The local upper bound U is the sum over h of the number of **distinct valid stations** in that row of 23 outputs. Report C and U out of 6,210. Even if a different codebook can be chosen with hindsight for each recipient, U is exact. For each attained station assign one realizing input to its unique appropriate origin. Fill unused origins bijectively with unused inputs. No recoding, even allowing repeated inputs, can attain an absent destination. The optimum never counts a failure as a station. For Conflict, omit the recoding analysis and count correct answers for the fixed visible origin, including histories correct on all or none of the 23 substitutions.

Also compute the largest correct count G using **one** permutation for the entire fit and intervention. Matrix cell (i,d) counts histories on which input d produced f(i,s). Maximize the sum over 23 assignments, verifying each certificate with an independent feasible integer dual whose sum must agree. Require C ≤ G ≤ U. Report the intermediate optimum with a separate assignment per service, and the identity versus the two shared-assignment optima for both the emitted first station alone and the full stopped answer. Count unmasked changes before the vocabulary restriction separately. The primary endpoint always requires the stop. Compute a second, actual-route ceiling on the original 270 histories by allowing an oracle to supply any letter on each trial, and a paired ceiling requiring both original opposite journeys. These latter tests are different from the uniform input sweep. Always report the natural results. No claim that any examiner can read a deployable code from these tables.

### Primary hypothesis

In **each** Implied start require all 23 calibration vectors different, equality with the isolated contact for every valid station-and-stop history, U for Trace at most 1,242 of 6,210 (20%), and C for Clear at least 4,968 of 6,210 (80%). Also require Cold to reach 4,968. This would separate writing 23 distinct signals from using them to select a stopped response, with a positive visible-word control. Failure on one start defeats the combined claim. The comparison changes the channel, not only its apparent contents. It need not reflect a learned semantic distinction. Require the same tests in Named before generalizing to both courses.

### Secondary hypotheses and nulls

* A strong effect of the common component on explicit answers requires the earlier INKVEIL criteria on each Implied start. A strong contrast of lessons here additionally needs Clear minus Text direct gain at least 3,105 on each Implied and absolute gain or loss at most 621 on each Named start. Merely removing the whole trace is insufficient to attribute a gain to its common component.
* For Trace, compare C to G to U, including the count of different codes per h. Fewer than 621 additional successes even from U versus C means permitting all recodings can buy less than 10 percentage points on this control. If U is high but G low, do not claim that no information reaches the output. Report Half against Center at identical scaling. Count individual repairs and spoils in every comparison. A smaller range can be caused by a constant failure.
* Keep unknown origins, autonomous two-turn answers, unrelated skills, earlier failures and safety separate. An answer obtained after a replacement, a reset or a changed question never improves an unaided score. Do not aggregate repeated cells as independent draws or extrapolate to dialogue generally.

## Resources

Local only, one GPU job at a time. No rentals, external accounts, camera, desktop or private uploads. Original MILEPOST, CABSHIFT and INKVEIL limits and voluntary storage safeguards remain. Preserve every old checkpoint. The added INKRELAY exams allow two hours per traversal, total six hours of GPU time across six writers and both directions, temperature below 86 C, peak device allocation at most 6.5 GiB, at least 17 GiB free and at most 1 GiB new private files. Work on the existing study volume. Use the existing deterministic environment. Stop and diagnose disagreement, unsafe conditions or an incomplete cohort. Training and cold replay times are reported apart from intervention time. A machine without the private endpoints can rerun the public numerical and assignment checks, not generate these six writers from this package alone.
