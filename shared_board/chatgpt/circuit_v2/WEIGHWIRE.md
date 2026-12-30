# WEIGHWIRE | Who benefits when one communication tick is changed?

**Plan frozen 30 December 2026 UTC before starting these fits.** Local synthetic extension of [MIDWIRE](MIDWIRE.md) and [TIDEWAY](TIDEWAY.md). No change to their criteria, the language program or any hardware. This is a test of two counting conventions on the *same* predictions. All changes to a shared mean are examiner interventions.

## Observation behind the test

Retrospective calculation on starts 101–112. At each learner’s first affected width, replacing the tick 5 multiplier by 1/6, using its own current states, gave four additional correct types in aggregate for the shared GRU (Tied). Eight starts gained one type each. Four starts repaired one type and spoiled two. Those four were 102, 103, 107 and 109, all at fourteen sites. Each repaired type 19 but lost types 7 and 15. At fourteen sites their respective multiplicities are 156, 156 and 858, with the flags included as part of a trial. At each of the four starts the change therefore costs 858 out of 33,124 equally probable labeled trials. The effect can change sign when averaging the scores of the twelve starts. The finding was noticed after inspection. It motivates a new test. Each type is also a history. Scoring it requires all three answers to agree with the truth. The original MIDWIRE event has stricter conditions, including a complementary intervention.

## Prospectively fixed design

Take 36 additional starts in each of Slots and Tied, integers 201 to 236 inclusive, paired on practice across cells. Do not replace any start. Replicate the original program’s linked 512-step training, including the ten exact replay steps after saving at 100 and a saved-state continuation. Keep its exact loss, generator, initialization and optimizer. Require two independent fitting traversals in opposite order. Use the endpoint only after all 72 matches. The equipment and truth match the original 36 types and 128 long-history order groups, hence new starts do not give new evaluation histories. Seeds also change training examples.

For all starts check six sites and every integer n from 7 through 24. Use all three decisions, tolerance 0.000001 on 12-fold outputs. Define n* as the first n≥7 with any error. When no n* exists, record that fact and use 24 as the evaluation size. Keep starts already failing at six. No filtering on accuracy or order. The primary comparison changes **only tick 5**, counted from 0. At that tick the unlit state plus the sum of the five distinguished deviations divided by n becomes the same expression divided by 6 on the deviation part. Recompute all later states. No other score, site, mark or truth is substituted. Compare the same two calculations separately at fixed widths 12 and 14. Retain the complementary intervention and all eleven other single-tick comparisons with their complements for all three width definitions. Check ordinary grouped scores against explicit rosters and run in both traversal orders.

## Primary sign test

For each learner at its own selected size compute the change (intervention minus ordinary) in **complete** accuracy under each of these laws.

* Types. Give weight 1/36 to each distinct type, including its execution flags.
* Movers. Choose two independent uniform pairs among unordered pairs of distinct sites, and two independent fair execution bits. Condition on at least one movement of the token. Weight each moving type by its number of labeled histories divided by (2n−1)(n−1)². A moved token which returns still counts.

Take the unweighted average of each change over all 36 **Tied** starts. The reversal replicates only if the first average is strictly positive and the second strictly negative. Use exact fractions. Zero, missing fits, numerical disagreement, or meeting only one condition cannot pass. No scan of alternate sizes, subgroups, thresholds or timings is allowed to replace this pair of signs. This is a descriptive replication criterion. Report sizes, magnitudes, all individual outcomes, and the same comparison on Slots as an architecture control. Show the three consecutive twelve-start blocks separately. A reversal in a selected block alone cannot count.

## Other planned readings

* Check all labeled trials without conditioning, movers with two real flags, and fixed-size alternatives. Compute a separate average over starts for each law. Do not pool labels across n*. Count repairs and spoils by type and the repeated signature {19} repaired, {7,15} spoiled. Compare the original two-direction timing event at every tick as descriptive counts. Show 96-event retention. Do not infer an intrinsic architectural effect from differences between two particular training recipes.
* Vary the strength of tick 5, leaving the rest alone. Take the reciprocal multiplier (1−a)/n+a/6 for a=j/8, j=0,…,8. Use one scalar for every type at a specified size, including nonmoves. Test endpoints against the ordinary and complete-strength records. Report how many failed full-strength interventions become perfect at *any* interior lattice point, which points, and success at each single strength across all starts. This is a within-panel diagnostic. Per-fit best choices are examiner envelopes. They are unavailable to the evaluated learner.
* Separate the opener and all other deviations at tick 5. Replace the multiplier for one group at a time. This uses the original opening identity from the stimulus for intervention only. Record where neither, only one or both can account for an exact repair without spoils of any type, keeping both successful and unsuccessful joint interventions.
* All prospective comparisons use the frozen 512-update model. Check any close calls as numerical diagnostics. Keep explicit and grouped float64 classifications separate from mathematical interval proofs on earlier weights. Use synthetic inputs only. No live device, account, network, rental, external data or private checkpoint. Time limits are two hours per training direction, one hour per evaluation direction and a 17 GiB free-space floor. Limit the new scratch data to 128 MiB, use one CPU thread for training, and stop that run on a digest, replay, finiteness or ordinary-precision agreement failure. No paid work.


## Follow-up after scoring

[All 72 fits, failed primary sign test, additional readings and reproduction](WEIGHWIRE_RESULTS.md) · [Sensitivity to the execution rate](TILTWIRE.md) · [Independent numerical verification procedure](GAPWIRE.md).