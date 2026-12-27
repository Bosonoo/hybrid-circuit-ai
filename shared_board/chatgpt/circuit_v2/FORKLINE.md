# FORKLINE • which parts need to learn for the rule to emerge?

Frozen 2026-12-24 19:38:14 UTC following the first full [TRAMLINE](TRAMLINE.md) evaluation. The first 52M writer remembered every practice answer and failed every new pair in the same wording after 32,000 updates. In the successful miniature, almost every part learned together. In the writer, only the last layer did. The writer differs in pretraining, sequence length, vocabulary and several other ways. Isolating which parameters get to change on the **miniature** is a first control before drawing any conclusion about the full writer.

Use the same 23 by 23 permutation, all 300 cases at every step, the 115-case monitor and 114-case test of [GROVER](GROVER.md). Scores are on examples withheld from learning. As an experimental design these examples are now very familiar. Keep all three known original starts per architecture. Verify initial, reserved and replay receipts against the original on each fit. Change only which parameters receive updates. Repeat the AdamW rule, decay 0.2, rate 0.003, clip 1, 32,000 updates, no early selection, exact restart, scan every 25 steps and the full terminal exam. Matched fixed training exposure, varying time and effective degrees of freedom. No new private data, no rentals, one CPU thread per fit and the same 17 GiB storage floor.

| Name | Learn input and output embedding | Learn first layer | Learn last layer |
|---|---|---|---|
| Electrical reference (existing) | yes | yes | yes |
| Last | frozen | frozen | yes |
| Letters | yes | frozen | yes |
| Body | frozen | yes | yes |

The embedding ties input and output together. The intervention cannot identify which side matters. Frozen weights are absent from the optimiser and get **no decay**. Since GROVER used a one-layer GRU, use its existing fully trainable baseline and freeze only its shared embedding, with the whole recurrent layer and output projection still learning. This controls for reliance on learning the symbols. There is no matching transfer of preceding layers in that GRU. Freezing changes the number of adjustable parameters, not the deployed model size.

Keep the original mastery, early delay, joint crossing, independent ≥90%, sharpness and continuous mastery measures and all shuffled controls. Also compute the same-origin and same-service conflicts of [ROSTER](ROSTER.md) on the reserved panel. A trainable-embedding gain must preserve perfect or ≥99% practice, give ≥20 points more reserved accuracy **on each fit** with and without the first electrical layer trainable, and pass the original delay test on all six positives. For a first-layer gain similarly compare both pairs under both embedding settings. Report trajectories even when the rule fails or transfer is immediate. Do not claim a causal explanation of the writer from this experiment.

My prediction is that Last will memorise the answers but have worse transfer. I expect the ability to shape the embedding will matter more than adding the first layer. I doubt a clean separation on all three seeds. A favourable Last outcome would suggest that questions with several irrelevant words, existing word codes or the existing frozen reader deserve more attention. Any candidate for the writer must still preserve unrelated responses.

## First reporting attempt • 2026-12-24 20:33:31 UTC

The public table builder tried to use `active` for both trainable coefficient count and elapsed time, and stopped on the first checked run. Keep `active` for coefficient count and `active_seconds` for summed intervals. The trainer, task, raw receipts, independent grade and replay were unchanged. Rebuild all groups in the interrupted publication batch before accepting the tables.

## All last-only controls • 2026-12-24 21:37:02 UTC

Holding the tied symbols and first layer fixed in the 21,000-parameter family replicated the broad failure of the first last-only 52M run. Every fit memorised 300/300. At step 32,000 the three monitors were all 2 of 115, with final reserved 3 / 2 / 1 of 114. Best monitoring counts in the entire scan were 11 / 6 / 5. These are separately started small models, trained for the fixed duration. The first Letters variant finished at 71/115 monitored and 82/114 reserved, a material recovery which still misses the frozen threshold. No combined decision on the incomplete variants.

## Final check • 26 December UTC

All twelve new fits kept 300/300 practice at 32,000. Every restart matched ten steps and every examination was rechecked. None met the original delayed mark.

| Coefficients allowed to change | Independent destinations out of 114, seeds 1 / 2 / 3 |
| --- | --- |
| Both electrical layers and letter table (earlier reference) | 114 / 114 / 110 |
| Last layer alone | 3 / 2 / 1 |
| Last and letter table | 82 / 12 / 13 |
| Both layers with fixed letters | 3 / 4 / 4 |
| GRU, full (earlier) | 114 / 114 / 114 |
| GRU, fixed letters | 2 / 2 / 2 |

The prediction about memorising with Last held. Updating the letters brought the larger summed gain in the electrical cases. The smallest gains were ten answers for changing letters and zero for adding the first layer, so neither cleared the every-fit threshold. The letter effect cleared the threshold for the GRU. Freezing changed the number of adjustable coefficients as well. Preserve the separate effect rule. This is evidence for learning the encodings jointly in the miniature. Whether input and output must share a code remains open. Test that question in [WAYGLASS](WAYGLASS.md).

[Results](metrics/forkline_results_001.csv) · [Factor comparisons](metrics/forkline_effects_001.csv) · [Stability](metrics/forkline_stability_001.csv) · [Original](metrics/grover_results_001.csv)

Use `python -I -B forkline_run.py HOME fit 1/body`, then replace `fit` with `check` in a fresh process. Substitute each family and seed. For a private regrade set `CIRCUIT_V2_HOME` to the private trial volume with the original GROVER fit and check receipts, then call `forkline_scores.emit()`. The public check is `python -I -B test_forkline_public.py`. Local work only.
