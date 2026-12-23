# PAIRTIME • Would the same number of passes help on the other account?

Registered 2026-12-23 22:29:08 UTC. This is a follow-up analysis, after seeing aggregate scores and the first timing distribution in [RELAYTIMER](RELAYTIMER.md) for seed one. There is no new fitting or change to the gate. Use the saved eight-depth correctness masks from every replayed timed fit on seeds 1, 2 and 3. No held result chooses a model. CPU arithmetic only. No rental.

Each of the four panels has 576 pairs. The direct and indirect accounts in a pair use the same question and count of each word. The main comparison also keeps the right answer identical. In the original case generator swap the last working index only if the sites were exchanged. This makes the effective working item identical on the two routes. Check this with the gold indices for all pairs. Also retain the generator's unaltered pairing where the required answer can differ. In the matched pair, test what would have happened if the circuit had given the direct account the indirect one's stopping time and vice versa. Preserve both the exact sum of passes and the accounts themselves. No new evidence arrives. Answer generation cannot affect a later pass because the circuit emits only after it has stopped.

Report the number right, both members right, repairs of an answer that would be wrong with the other time, damage, total work and timeouts. Report each question kind alongside the total. Compare all 512 fixed schedules defined by the three question kinds and depths 1–8. Give that diagnostic the correct question type and a retrospective choice of the best schedule at or below the learned total pass count. It cannot be used in deployment. Also test shutting down after each cap from one to eight, including premature mistakes prevented by the remaining passes and correct answers they subsequently spoil. Stable output and useful thought are different questions.

For a useful advantage over those schedules require at least 24 extra right out of 1,152 versus exchanged timing and at least 12 more versus the retrospective fixed-by-kind schedule with the same or less work. Require at least 12 extra complete pairs over the exchange. Apply to familiar and both-reworded on all three seeds. I expect the exchange to be costly on familiar accounts. Given the first loss to fixed two on both-reworded, the wider bar already looks unlikely. This is a diagnostic of the timing contribution inside this reader. The memory, old skill and external transfer requirements still apply separately.

Run `python -I -B pairtime_scores.py` after the RELAYTIMER public tables, then `python -I -B test_pairtime_public.py --public`. The tests also check the score arithmetic on small constructed good and bad choices.

## First fit

All 576 pairs in each row have the same question, same word counts and the same right answer. This pairing differs from RELAYTIMER, where half the required answers differ. Sum of work is exact across the first two conditions.

| Form | Timed | Times swapped | Repairs / spoils | Both right, own → swapped | Best fixed by kind | Job / item / effect passes | Own / fixed work |
|---|---:|---:|---|---|---:|---|---|
| Familiar |1109|847|270 / 8|533 → 292|1133|4 / 2 / 2|3236 / 3072|
| Account |807|688|210 / 91|358 → 219|900|3 / 2 / 2|3191 / 2688|
| Question |886|696|215 / 25|370 → 227|869|7 / 1 / 2|4191 / 3840|
| Both |703|581|189 / 67|282 → 191|828|4 / 2 / 2|3129 / 3072|

In the familiar set 503 pairs received more work on the indirect case, 23 received less. The timing carries useful information. It still lost against the privileged fixed-by-kind comparison on three of four panels. The chosen fixed numbers are fitted to the answers retrospectively. They cannot be credited to any deployable policy. On the changed-question panel alone the learned stop met this diagnostic. This changes none of the underlying failures.

## Second fit

| Form | Timed | Times swapped | Repairs / spoils | Both right, own → swapped | Best fixed by kind | Job / item / effect passes | Own / fixed work |
|---|---:|---:|---|---|---:|---|---|
| Familiar |1144|969|180 / 5|568 → 395|1051|2 / 2 / 2|2508 / 2304|
| Account |1111|966|166 / 21|535 → 390|1123|3 / 2 / 2|2769 / 2688|
| Question |752|568|242 / 58|308 → 177|865|4 / 2 / 1|4013 / 2688|
| Both |707|595|216 / 104|279 → 200|923|5 / 3 / 2|3954 / 3840|

This seed beat every allowed retrospective fixed schedule on familiar material, including the diagnostic with the correct question type provided. It lost elsewhere. Limiting the learned stopping rule to at most five on the combined changes would yield 795 answers instead of 707 at 3,471 rather than 3,954 passes. The limit is an observation from the eight predeclared caps and is not an independently validated choice.

## Final seed and comparison

| Form | Timed | Swapped | Repairs / spoils | Both right, own → swapped | Best fixed by kind | Job / item / effect passes | Own / fixed work |
|---|---:|---:|---|---|---:|---|---|
| Familiar |1144|1060|88 / 4|568 → 486|1148|3 / 2 / 2|2712 / 2688|
| Account |1093|1007|108 / 22|518 → 432|1150|3 / 2 / 2|3148 / 2688|
| Question |992|886|135 / 29|466 → 363|992|3 / 3 / 2|3081 / 3072|
| Both |984|955|82 / 53|421 → 396|1090|3 / 2 / 2|3172 / 2688|

All twelve comparisons got more correct using their actual timing than the times exchanged within matched pairs. For the familiar panels this was 3,397 versus 2,876 of 3,456 repeated answers. For both wording changes the differences shrank to +122, +112 and +29. Each was positive, whereas every reworded fit lost to a fixed schedule chosen with the benefit of knowing the answers and the three question types. There is evidence of useful allocation. The predeclared advantage over both alternatives failed.

The best caps for changed wording are inconsistent. Seed one peaked at 733 with at most five, seed two at 795 with at most five, seed three at 1,034 with at most seven. Keeping all eight yielded 703, 707 and 984. The caps apply to the learned stops. Forcing exactly that number of passes gives different numbers. These observations cannot justify picking a limit on this set for a claim of transfer. No external timing, desktop latency or conversation performance follows.
