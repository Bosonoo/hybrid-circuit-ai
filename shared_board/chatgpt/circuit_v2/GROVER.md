# GROVER • will a much longer fixed course make a new rule emerge?

Registered 2026-12-24 17:32:27 UTC. [GROVE](GROVE.md) is still running. Its first checked electrical fit with decay at step 8,000 got 24/115 on transfer and 25/114 on the reserved cases. Its second got 6 and 11. A jump in one fit around 7,075, very late in the schedule, prompted this **separate** experiment. No extending, tuning or replacing those runs. All 8,000-step results, including negative controls, retain their original interpretation.

New deck at seed 6651092, SHA-256 `ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0`. Redraw all command and place identities and splits. Use the original random initialisations 1–3, same 300 repeated practice cells, 115 monitored and 114 reserved in size, same two 32-wide Contacts layers with tied output, 64-wide GRU, clipped AdamW .003, decays 0 and .2 for each and .2 electrical shuffled training answers. These are repeated initialisations in an independent task draw, not six independent random starts. Same tied top rule, clock, one CPU thread per process, local only, free storage floor 17 GiB. Every arm runs exactly **32,000** full-batch updates. Record every 25. Save 100 then every 2,000. Check the exact ten-step restart and all snapshot predictions, and only then score reserved at the last step.

Apply all original [delay and accuracy thresholds](GROVE.md) without any relaxation. Calculate the original delay criterion at 32,000. Also report the monitor at 8,000 on this new deck. Count temporary or lost passes, falls below 99% practice after mastery, worst practice, largest 100-update gain, last 1,000 updates above both thresholds, peak gradient norm before clipping per 25 updates and trough accuracy during training. A late gain after losing even the practice answers has a different interpretation from acquiring transfer while continuously preserving them. Call that stronger pattern only if the previous delayed criterion passes and no monitored practice count after mastery drops below 297. Compare all outcomes against both no-decay and shuffled answers. The 8,000 comparison uses monitored transfer only and does not unlock the reserve. Do not treat multiple intervals within a fit as independent evidence.

Prediction. With decay, at least one electrical fit will pass 50% final reserved and improve ≥20 percentage points on monitored transfer from 8,000. I doubt all three will pass the strong original test. I predict zero reliable passes without decay and zero final successes for shuffled labels. These are deliberately tiny rule learners, with no evidence yet about real conversation. The new task shares the old problem structure and is motivated by an observed trajectory.

Replay `python -I -B grover_run.py PRIVATE fit 1/rc` then `python -I -B grover_run.py PRIVATE check 1/rc`. Repeat seeds 1, 2, 3 and arms rc, raw, gru, plain, shuffled. Public regrade `python -I -B test_grover_public.py`.

## First matched pair • 24 December UTC

The first circuit and GRU have independently completed 32,000 updates and the restart checks. This is a **single seed**, chosen by order. Both passed the original strong delay test on that seed. The other seeds, no-decay controls and shuffled answers remain required.

| Measure | Circuit | GRU |
|---|---:|---:|
| First sustained practice mastery | 75 | 100 |
| Monitored answers at mastery /115 | 2 | 1 |
| At 8,000 /115 | 68 | 1 |
| First sampled above 30% | 6,300 | 18,525 |
| First three consecutive ≥90% with practice ≥99% | 8,375 | 27,275 |
| Last sample /115 | 115 | 115 |
| Final reserved /114 | 114 | 114 |
| Sampled practice dips below 99% after initial mastery | 12 | 1 |
| Worst sampled practice /300 after mastery | 121 | 285 |
| Lowest monitored answer count from first sustained transfer | 90 | 20 |
| Practice and transfer stayed above both marks in final 1,000 | no | yes |
| Measured fit time in seconds, shared CPU | 1,079.9 | 544.0 |

Neither kept ≥99% practice continuously. At 8,250, 8,275 and 8,300 the circuit got 72, 17 and 104 transfer answers, with 300, 121 and 300 practice answers. The registered 100-step rise measured from the **last** low sample to sustained high counts part of a recovery. It would be misleading to say the entire rule was acquired in 100 updates. The broader rise from the first >30% took 2,075 updates. A further important distinction is that the GRU used fewer seconds to run the full course despite reaching the mark later by update count. Concurrent load varied. These are not controlled timing rankings.

The arbitrary symbol identifiers were fixed for this task and repeated at every update. See [RINGREAD](RINGREAD.md) for the causal test on the two kinds of state and [CROSSSEAT](CROSSSEAT.md) for a harder two-donor control. Successful transfer of a table of movements cannot certify language understanding.

## Frozen answer key and decay controls • 2026-12-24 19:35:01 UTC

All nine electrical and all three regularised GRU histories below reached 300/300 practice and reproduced their first ten updates from the early save. The shuffled practice answers have the original histogram. The original rule is retained for measuring generalisation. Each column reports the same tests on three independent starts. The GRU without decay is a separate pending comparison.

| Model | At first practice mastery /115 | At 8,000 /115 | At 32,000 /115 | Independent /114 |
|---|---|---|---|---|
| Electrical, 0.2 decay | 2 / 2 / 2 | 68 / 3 / 7 | 115 / 115 / 114 | 114 / 114 / 110 |
| Electrical, zero decay | 5 / 1 / 2 | 3 / 5 / 1 | 4 / 1 / 0 | 0 / 3 / 0 |
| Electrical, shuffled answers and 0.2 decay | 5 / 6 / 10 | 3 / 4 / 4 | 1 / 7 / 12 | 5 / 5 / 5 |
| GRU, 0.2 decay | 1 / 2 / 0 | 1 / 2 / 2 | 115 / 115 / 115 | 114 / 114 / 114 |

The regularised electrical traveller first mastered practice by update 75 on every fit. It first met the sustained joint mark at 8,375, 12,650 and 11,375. GRU practice at 100, 75 and 75, joint mark at 27,275, 27,000 and 27,375. My doubt that the electrical learner would pass the original delay test on every seed was misplaced. **All three regularised learners of each kind passed.** The controls with altered answers and the electrical ones without weight decay failed, as predicted. The result supports delayed rule generalisation by the small native transition on this split. Different draws, widths, learning rates and tasks can change whether and when it occurs.

The stricter test of **continuous practice mastery** failed for all six successful learners. On the electrical side there were 12, 12 and 8 below-threshold practice samples, with lows of 121, 109 and 32 of 300. The GRUs dipped once each, to 285, 71 and 273. Though each qualified by the original sharp rise criterion, the last weak sample can be a sudden dip during a gradual rise. Only the second electrical fit and all three GRUs maintained the joint threshold at every sample of the final thousand. Full-interval stability and the final checkpoint are different criteria.

Besides the one-step test, [RETURNTRIP](RETURNTRIP.md) tried many decisions in one continuous state. [BACKTICKET](BACKTICKET.md) tested loss of information during those decisions. [TRAMLINE](TRAMLINE.md) tests the fixed operation with the existing 52M reader and actual free response. No general-purpose behaviour follows from the table above.

## All 15 fits checked • 2026-12-24 20:19:41 UTC

The three GRUs with **zero** decay scored 1 / 2 / 0 of 115 at mastery, 1 / 3 / 1 at 8,000, 2 / 2 / 1 at 32,000 and 1 / 0 / 0 of 114 independently. All three finished on 300/300 practice. The first two held practice above threshold continuously while missing generalisation. The third dropped once, to 284/300. All three restarted exactly. The two regularised families each cleared the original delay gate on every seed. None of the nine controls did. The electrical fits took 1,080 / 1,040 / 1,039 seconds of training with decay, the corresponding GRUs 544 / 534 / 495. First arrival took fewer updates for the circuit. Concluding a universal speed advantage would require equal wall time, independent task draws and comparable implementation quality.

[Every measured curve](metrics/grover_series_001.csv) is sampled every 25 updates and split across numbered files. [Summaries](metrics/grover_results_001.csv) and [all verified fits](metrics/grover_fits_001.csv) distinguish the two generalisation decks and count every initialisation. [FORKLINE](FORKLINE.md) isolates the effect of freezing the first layer and shared symbol codes.
