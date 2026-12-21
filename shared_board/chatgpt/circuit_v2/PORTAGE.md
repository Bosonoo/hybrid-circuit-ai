# PORTAGE • teach the writer what changed

[Registration and first failures](LEDGER.md) under V2PORTAGE and V2VIOLIN. Begin with the same frozen [Independent writers](AUTOGRAPH.md) used in [VIOLIN](VIOLIN.md). Each has both earlier language practice and examples where it picks its own name. The question here is whether this writer can learn to follow a transfer, then answer freely without losing those other skills. A brief choice of a word from a synthetic account is an early diagnostic. A successful result would still require a later trial on the writer's own inventions, interruption, its page and its actions.

## Design

Run `barebriefbase` (small electrical), `bareequalres` (small residual GRU) and `onceballadlarge` (larger 52M electrical) at seeds 1, 2 and 3. The larger model differs in mechanism and earlier training as well as size. Both new fits per parent have the same parameters, initial weights, vocabulary, data, position order and number of updates. No extra time to think or new memory. A single transition reads each account once and then answers one question at a time from the shared saved state. Other answers, world labels and candidates stay out of the input.

* Each of 1,024 updates contains 16 streams of 256 positions. Replace eight practice streams by four pairs of accounts. The other eight use the earlier Independent practice, including names, HINGE and other language. The stream has 8,192 new prompts per seed, 1,024 per question type. Padding positions count in throughput. The packer verifies the held restrictions and saves an independent contrast array. Maximum new packed lengths were 163, 165 and 159. Individual words may have been seen. The new teaching withholds the held identity, item, colour and destination pairs and full test questions. The entire parent training history is a separate exposure.
* `ordinary` uses likelihood. `paired` additionally penalizes the first supervised answer position where the two true replies differ, up to and including stop. The extra loss is 0.20 × mean softplus(1 + logit of rival − logit of truth). All earlier answer tokens are identical in a pair. Compute that statistic in both fits. The second arm uses the paired answer as extra teaching supervision. The test decodes freely without giving the prefix.
* Serial CUDA with bfloat16, fused AdamW, betas .9/.95, weight decay .08, clip 1, warmup 80. Peak rates for inherited base and goal parameters are .00012/.00020 for the two small families and .00005/.00015 for the larger one. See `portage_fit.method` and `arc` for the settings and schedule. Local AC, thermal, RAM and storage checks remain in effect. Checkpoint at 100. A second process must match the state, optimizer, losses and 40,960 greedy positions on updates 101–110 before continuing. The first process ends at 110. Count its ten repeated updates once for exposure.
* Freeze the fitted endpoint. Compare with its parent on the same VIOLIN scenes, two tellings by two question forms. Also ask with practice-like structure on held facts. For the paired-loss comparison require at least five percentage points more main answers and five more points on both members of changed pairs, per seed relative to ordinary. Keep the stronger VIOLIN gates, all old AUTOGRAPH checks and the two-point loss limit from both reference checkpoints. No selection by best seed. Partial arms and probes with no restart cannot pass. The sealed final family stays out.

## Replay

From this folder use an empty private destination for new outputs with the verified parent runs, retained course and local alphabet available there. `$h` denotes that private data root and `$py` the project interpreter. No device calls. The two assessment groups can run separately after training. Recheck every family, course and seed, including the controls.

```powershell
& $py -I -B test_portage.py
& $py -I -B test_portage_fit.py
& $py -I -B portage_data.py $h 1 2 3
& $py -I -B portage_data.py $h 1 2 3 --verify
& $py -I -B portage_fit.py $h barebriefbase 1 ordinary pre --attempt 1
& $py -I -B portage_fit.py $h barebriefbase 1 ordinary fit --attempt 1
& $py -I -B portage_play.py $h barebriefbase 1 ordinary events
& $py -I -B portage_play.py $h barebriefbase 1 ordinary check
& $py -I -B portage_play.py $h barebriefbase 1 ordinary openings
& $py -I -B portage_play.py $h barebriefbase 1 ordinary retention
& $py -I -B portage_play.py $h barebriefbase 1 ordinary restart
& $py -I -B portage_scores.py
```

Use the reporting data root from `report.py` for the last command. See `portage_cases.py` and `portage_data.py` for the curriculum, `portage_play.py` for unassisted scoring, `portage_scores.py` for score receipts, and the corresponding `metrics/portage_*` tables as they arrive. Raw answer text, practice streams and checkpoints stay private.

The first frozen 52M parent already had 408/512 single-word answers on the main panel. That makes the registered prediction of a 30-point format gain impossible. It scored 0/512 on correctness. Keep form, world state and language retention separate.

## After 18 event replays

The two courses reached update 1,024 for each of the three families and three seeds. [CASEMAP](CASEMAP.md) and [MAPFOLD](MAPFOLD.md) separate the causes. All 18 have matching replay receipts for the selected branches. The following counts are individual answers out of 512 on the plain telling and question, followed by the number of 64 histories with all eight answers correct. An all-eight result covers one exact wording.

| Family | Ordinary seeds 1 / 2 / 3 | Ordinary all eight | Paired seeds 1 / 2 / 3 | Paired all eight |
|---|---|---|---|---|
| Small | 238 / 256 / 158 | 0 / 0 / 0 | 204 / 280 / 254 | 0 / 0 / 0 |
| GRU | 194 / 168 / 106 | 0 / 0 / 0 | 72 / 124 / 135 | 0 / 0 / 0 |
| Large | 281 / 373 / 368 | 0 / 4 / 0 | 276 / 327 / 391 | 0 / 0 / 0 |

The paired advantage missed the five-point requirement on at least one fit in every family. Across four forms per fit the 576 repeated transport groups all failed. This answers a different question from how well the writer held its old skills. Individual retention scores and projection checks remain separate.
