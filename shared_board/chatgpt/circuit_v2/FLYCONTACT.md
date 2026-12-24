# FLYCONTACT • let each branch modulate what reaches the shared electrical current

Protocol frozen 2026-12-24 10:08:33 UTC. [FLYFOLD](FLYFOLD.md) and [FLYSETTLER](FLYSETTLER.md) continue. On the first two seven-value fits, varying stimulus length during lessons produced no complete fresh 48-event groups at any of six schedules. [FLYROT](FLYROT.md) shows that imposing a geometry on six unrelated people can make the result depend on how we number them. The next study separates **which information reaches a junction** from whether a large circuit or a special spatial layout is needed. This is a mathematical experiment on the shape of a connection. No measured connectome, copied cell anatomy, claim of biological equivalence, desktop, outside data or rental.

## Problem and physical interpretation

After C and E trade, should E have the notebook? If the notebook was with C, yes. If it was with B, no. With the same opening activity up to relabelling, E has the same voltage, the same contact, the same overall mean and the same slow trace on the first tick of the exchange. An ordinary local update cannot tell these cases apart *on that tick*. It may still use subsequent evolution of the mean. A presynaptic conductance could pass information about the coincidence between being active and seeing a contact. No controller is told to swap, ignore, write or remember.

Use the existing compact six interchangeable people and one inhibitory trace. Keep the 16 earlier sensory channels including explicit event types and participant indicators. These engineering labels make this a controlled reasoning test. At every tick each local branch sees exactly the same six visual values as before. They are two local indicators and four common lights. For current activity p and those observations x use a shared learned scalar conductance g = 2 sigmoid(b + w x), initial b and w zero. Compare these currents sent to every local unit. The existing slow trace remains unchanged in every arm.

* Ordinary. Mean of p. Reuse verified matching FLYSETTLER fits where available, or reproduce them independently under the exact schedule.
* Together. Mean of the six elementwise products gᵢ pᵢ.
* Separate. Mean of g times mean of p. Identical coefficients, sensory access and state. Evaluate both expressions in every new arm. The only forward difference is whether the branch combines its own two values before pooling.
* Shift. Mean of gᵢ p from the next person in a cycle. Same multiplication and range with the association broken. Train with a fixed shift. At test also switch the trained Together arm to Separate and Shift without fitting. Check a common relabelling, and an exact unchanged sham. Relabel with the ordered list [4,1,3,0,5,2], mapping each new index to its old index. For the short mixed panel, pad only after the final scored tick, never scoring padding. Rebuild ordinary independently and compare with FLYSETTLER when the corresponding fit has completed.

## Method and rejection conditions

Both the bounded electrical cell and its matched shared GRU. Seven persistent numbers. 211 versus 217 base weights, seven extra on every branch alternative, no other new trainable coefficients. Initial forward agreement, gradient flow, controlled first-tick ambiguity, parameter count, participant relabelling, split-run continuation and future-input isolation checks before fitting. Identical 512 Adam updates, 32 examples per step, step-100 recovery including live voltage, next ten updates and final reverse evaluation as FLYSETTLER. Use its varied three-event curriculum only (3, 4 and 5 visible ticks permuted within a lesson). Keep intermediate label supervision and opening consistency weight two. No wrong item supplied in a scored answer. Seeds 1, 2 and 3. Local one-thread CPU jobs with 17 GiB spare and no charge.

Keep the earlier transfer, longer pause and six-event tests. Reserve 64 paired endings at indices 704 to 767 in the deterministic shuffled held list. Use a fresh prefix from RNG 750719, length 45, with all 15 pairs equally possible and a third imagined in expectation. Test those same paired stories at 3 and 4 active ticks, mixed 3/4/5 and reversed mixed (shuffle with RNG 607941 independently per group), and 6 unpractised active ticks. One blank after each event. Also isolate the last three at the matched mixed timings. Permute people by a common change of labels. Each group requires six initial holders × two orders, no tie within 0.000001. Score the whole mixed and reversed group jointly. Track correct endings, first errors and recovery. The exposure, person labels and final responses are the same within a comparison.

Require ≥120/128 transfer and six-event groups and ≥56/64 short mixed groups, ≥48/64 joint long groups with a gain of ≥10 over **each** of ordinary, separate and shift, ≥32/64 on the new six-tick schedule, ≤1 group lost to the relabelling and ≥10 fewer joint groups when either branch alignment is removed at evaluation. Every seed must clear each requirement. A circuit-specific claim would also need ≥8 more joint groups than the corresponding GRU on each seed. Report every seed even when one fails. I expect branch-specific contact to resolve the first-tick ambiguity. I expect it to help some longer histories but still fail on sustained pulses. I do not predict a consistent cell advantage. A failure at short mixed histories takes precedence over a failure of long retention. No promotion into language or a device follows automatically.

## All 24 fits completed and replayed

The six seed and family columns below score the two orders and six initial holders together. The eight shared schedule comparisons per seed include every control. On **each** 48-event schedule, no one completed a group. Joint 0/64 for every fit. No long advantage or additional drop when the link was broken can be established from a floor. The prediction that this branch would improve tracking on the longer histories failed.

| Three-event ending on its own, varying exposure | Circuit 1 / 2 / 3 | Corresponding GRU 1 / 2 / 3 |
| --- | --- | --- |
| Ordinary | 0 / 0 / 0 | 0 / 0 / 30 |
| Together | 0 / 0 / 0 | 5 / 0 / 64 |
| Separate | 0 / 0 / 0 | 0 / 0 / 64 |
| Shift | 0 / 0 / 0 | 5 / 0 / 63 |

The GRU's occasional strong short result occurred with other wiring too. The matched inputs and all 512 updates, mid-run restores, predictions and losses are in `metrics/flycontact_*`. The first neutral-weight development check exposed rounding after rotating the voltages. Moving the gate in the opposite direction retained the mathematical mapping and also preserved the summation order when all the gates were equal. After that implementation fix all three checks passed before fitting. The choice of fixed shift has no physical interpretation for names.

Use the [local environment](FLYSWAP.md). For i in 1–3 run `python -I -B flycontact_run.py ROOT i check`. For each i, family A in `slots tied` and branch B in `ordinary together separate shift` run `python -I -B flycontact_run.py ROOT i A B fit`, then use `repeat` in place of `fit`. Public check with `python -I -B test_flycontact_public.py --public`. For private rebuilding use `python -I -B supplement.py --build junction25 --private`.
