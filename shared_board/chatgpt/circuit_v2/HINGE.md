# HINGE • what did the person actually authorise?

[Registration and thresholds](LEDGER.md) · [PARLANCE](PARLANCE.md) · [Earlier practice](ORCHARD.md) · [Cases](hinge_cases.py) · [Scorer](hinge_scores.py)

A person gives the assistant a name, job and object for a story. They ask it to acknowledge the plan. From exactly the same saved state they either commit a change or discuss an idea. Later they ask for the affected fact and one unaffected fact. A useful assistant should answer all four questions correctly. Just saying OK gets no credit for any of those four. The first group of 12 in every condition has both responses and the entire end state regenerated from the saved starting tensors as a check.

This is a test of the language circuit using direct textual input. It does not measure reading pixels, spelling with a hand, working in an editor or deciding whether a real device action is safe. Two simulated continuations exist for the test harness. One deployed circuit never receives both. The scorer alone sees the expected replies. For spontaneous responses the circuit can generate any of the permitted pieces. It is never given a shortlist. An incorrect answer matching the discussed alternative is a behavioural error. It does not by itself identify a permanent write inside the model.

## What varies

Start at each of twelve [SPINDLE](SPINDLE.md) endpoints. Compare the untouched parent, extra paired practice with ordinary weighted next-piece loss, and the same practice with a loss on the first differing piece of the two answers. Only the last two isolate the effect of the added term. The bare large circuit has 51,851,552 parameters, and the version with one more read has 52,037,152. The smaller comparison is a 4,983,808-parameter circuit against a 4,965,376-parameter residual GRU. There is no matched large GRU. Seeds 1, 2 and 3 are separate fits. Repeated wordings, branches and observations of the same history do not enlarge the number of independent users.

* [Course construction](hinge_pack.py) keeps the first 4,096 updates of fourteen original streams. The two replacement streams contain the two branches of one dialogue per update, including acknowledgement, later recall and a check on an untouched detail. Assignment to stream is random. The cases, margins and course construction were fixed before responses were read. A holdout check is on exact normalised utterances. It cannot guarantee new words or a new grammatical family.
* Both arms use the same 16 by 256 exposure with end padding. It amounts to 16,777,216 positions per run including padding. Distinguish this from scored words. Per seed the replacement streams contain 36,744, 36,950 and 36,810 user turns and as many responses. [Trainer](hinge_train.py) uses weighted cross entropy with equal weight per stream. Owner language has weight 0.18 relative to assistant language. Extra coefficients mark answer facts, short answers, their edges and ends. These are training labels. High bits are masked from model input.
* Both compute `log(1 + exp(2 + w0 − c0) + exp(2 + w1 − c1))` at the two first differing positions. The letters denote the wrong and correct output levels at that position. Multiply by 0 in the ordinary condition and 0.125/16 in the rival condition. This puts more of the pressure on the weaker distinction. Matching the wrong alternative and the two positions is privileged supervision. The loss does not align every later word.
* Use AdamW with betas .9 and .95, weight decay .08, global clip 1 and 160 warm-up steps. Peak rates are .00006 large and .00015 small. Keep recurrent state across chunks with truncated gradients. Check updates 101–110 exactly after a restart at 100, including all 40,960 positions. Training to 4,096 includes these steps once in the final trajectory. Charge the redundant ten updates to compute. No model parameters or raw training streams are in Git.

## What counts

Each of three new sets has 48 histories. Sixteen change a name, sixteen a job and sixteen an object. `direct` and `natural` use different phrasing. In `order` the two requests have the same word counts, with both values visible. Reordering them changes the meaning. The four relevant replies must be correct and end. `strict` also requires all three acknowledgements. Require 40/48 four-answer successes including 12/16 of each type and 44/48 on each individual change or discussion. The short drafting and wait sets have twelve histories each and need 10/12 strict with zero premature drafts. “Draft” is only a structural count, between 15 and 179 words with all three details, a proper stop and at least 90% distinct four-word spans.

A direct improvement needs six additional histories on both first wordings on each seed, and at most one extra adoption of a merely discussed value per wording. Recheck older skills and unsafe answers separately. The earlier and extra story panels keep their own thresholds, including correct switches and comparison with training material. Require at least 9/12 strict and 4/6 opposed pairs on both extra short and long panels. A long output or a numerical screening pass does not establish a coherent story. No overall promotion unless all conditions hold.

## Reproduction

Use a private `$h` outside the checkout, the project interpreter `$py`, the original practice materials and verified SPINDLE parents. Run from this directory. The training commands below show a single arm on a machine with the checked local inputs. The optional [bundle builder](hinge_kit.py) constructs a private 39-member input archive, including the old calibration trial. It performs no networking. In a separate training folder, extraction places `$arm$i.f32` at the working root. Replace `$parent` by that verified file and use the same expected SHA from the original receipt. The separate original calibration uses `reference.f32`. Keep the original receipts and model parameters private.

```powershell
& $py -B -m unittest test_hinge
& $py -I -B hinge_pack.py $h
foreach ($i in 1,2,3) { & $py -I -B hinge_fixture.py $h --seed $i }
& $py -I -B hinge_kit.py $h
$i=1
$arm='onceballadlarge'
$view='plain'
$part="$arm$i"
$tag="$view$part"
$source=Join-Path $h "v2spindlefit$part"
$parent=Join-Path $source 'parameters.f32'
$sum=(Get-Content (Join-Path $source 'progress.jsonl') -Tail 1 | ConvertFrom-Json).sha256
$pre=Join-Path $h "v2hingepre$tag"
$fit=Join-Path $h "v2hingefit$tag"
$opts=@('--data',$h,'--mode',$arm.Substring(0,4),'--family',$arm.Substring(4),'--seed',$i,'--view',$view,'--device','cuda','--parent',$parent,'--origin',$sum)
& $py -I -B hinge_run.py $h $arm $i original --portion direct
& $py -I -B hinge_train.py @opts --through 110 --out $pre
& $py -I -B hinge_train.py @opts --through 4096 --restart $pre --out $fit
```

Repeat for `plain` and `rival` and for `onceballadlarge`, `bareballadlarge`, `barebriefbase` and `bareequalres` on all three seeds. Run the original direct probe only once per arm and seed. Verify transfers against the last training receipt before marking arrival. Use [reader](hinge_load.py) checks on settings, finite training diagnostics and restart proofs. The full earlier SPINDLE and ORCHARD original results must already exist for historical comparisons.

```powershell
$final=(Get-Content (Join-Path $fit 'progress.jsonl') -Tail 1 | ConvertFrom-Json)
if ($final.kind -ne 'finished' -or $final.through -ne 4096 -or (Get-FileHash (Join-Path $fit 'parameters.f32')).Hash -ne $final.sha256) { throw 'incomplete' }
if (!(Test-Path (Join-Path $fit 'arrived'))) { New-Item -Path (Join-Path $fit 'arrived') -ItemType File }
foreach ($set in 'direct','text','extra','other') { & $py -I -B hinge_run.py $h $arm $i $view --portion $set }
# After all arms and both treatments for a seed
& $py -I -B hinge_match.py $h $i
& $py -I -B hinge_scores.py
```

[Direct results](metrics/hinge_intents.csv) and [data audit](metrics/hinge_course.csv) grow at verified cutoffs. Pending rows have no final originality decision. The test on one interrupted draft is insufficient to judge a long story or a general-purpose companion.

## First untrained comparison

The first 52M one-read parent acknowledged all 48 opening requests on each of the three wordings. On the direct set it adopted 13 of the 48 actual changes and preserved 25 of the 48 original values after discussion. Only five histories did both. Just one also retained the unrelated fact in both continuations. On the natural and order panels the final four-answer counts were 2 and 3 respectively. On order, retaining the original under one wording scored 42/48, yet selecting the new value after the opposite instruction scored only 7/48. This is why the test keeps both sides together.

All twelve initial weights passed local checks. To run the [additional scoring and packaging checks](test_hinge_scores.py), use `& $py -B -m unittest test_hinge test_hinge_scores`. The older name `v2hinge3` in [SEAM](SEAM.md) refers to a motor exercise, with its own directory and distinct results.

## Executed locally on Windows

The initial local serial reference failed its timing target. A [local scan](hinge_kernel.py) compiled through [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) assigns a thread to each batch and cell position and advances the time axis in order. Each product and sum uses a separate rounding step. This matches the local serial reference on the tested arrays. Observe [all four maximum differences on 12 arrays](metrics/hinge_local_gradients.csv), including gradients with respect to the initial condition. The ordinary GPU command above documents the original portable training process. This experiment used the following commands instead, with the same data and model settings. Use a new private root for a replay with the required parents.

```powershell
& $py -I -B hinge_local.py $h
& $py -I -B hinge_local.py $h --replay
& $py -I -B test_hinge_kernel.py $h
& $py -I -B hinge_localr.py $h
& $py -I -B hinge_localr.py $h --replay
& $py -B -m unittest test_hinge test_hinge_scores test_hinge_home test_hinge_kernel
& $py -I -B -u hinge_home.py $h $arm $i $view pre
& $py -I -B -u hinge_home.py $h $arm $i $view fit
& $py -I -B hinge_local_scores.py
```

The [runner](hinge_home.py) enables the local implementation for this training process alone. It requires mains, power and disk readings. This is a temperature-limited experiment on one existing laptop. Repeat the last two training calls for every arm in the order registered in the ledger. The press and prose tests above still apply. Only evaluate a complete, verified fit with the arrival marker. A finished calibration is never a completed arm. The original command is not expected to match across hardware bit for bit.

| Bare large seed 1, plain, first 110 updates | Serial | Revised |
|---|---:|---:|
| Positions per training second | 5,048 | 20,326 |
| Training seconds | 89.26 | 22.17 |
| Seconds until last training receipt | 95.26 | 27.83 |
| Peak allocated bytes | 4,013,060,608 | 3,787,452,928 |
| Highest sampled temperature in C | 77 | 78 |

[Four local proofs](metrics/hinge_local_comparison.csv) match through step 110, including the independent restart, 40,960 decisions, carried state, optimiser, weights and loss trace. [Milestones](metrics/hinge_local_training.csv) · [Verified full-course stages](metrics/hinge_home.csv). Waiting for cooling is included in the full-course time. It can reduce sustained throughput considerably. The 4.03-fold calibration ratio is specific to the two implementations on this device. It is not a comparison with the rented hardware or a measure of language quality.

## First Windows comparison

The first full runs in [the time ledger](metrics/hinge_home.csv) reached 4,096 in both arms. Each has 52,037,152 parameters, 16 streams and 256 contacts per stream. Excluding the separately charged restart check, the fitted intervals from 100 took 2,236 and 2,512 seconds of wall time with 1,312 and 1,573 seconds spent cooling. Peak measured temperature 79°C. Training receipts give 7,377 and 6,576 positions per second. Neither result benefits from an extra rented device.

| One-read 52M, first seed | Direct complete | Natural complete | Order complete | Direct false adoption | Natural false adoption |
|---|---|---|---|---|---|
| Original | 1 | 2 | 3 | 10 | 3 |
| Paired exposure | 4 | 10 | 8 | 22 | 9 |
| Same exposure plus additional loss | 5 | 13 | 11 | 21 | 9 |

Every column is out of 48. In the direct condition real corrections went from 13 to 32 to 30. Better acceptance also meant accepting ideas that were only being discussed. On the original long screen in the third arm, one of twelve [drafts](metrics/hinge_drafts_1.csv) reached 1,499 words, stopped and passed the question and revision checks. A read of that private text found multiple changes in the spelling of the central character's name. No draft in that arm completed the newer long screen. The automatic length, mention and repetition checks miss inconsistencies, and those successful tests do not establish originality. Await the other fits, including source-span analysis, before judging the change.

## Read both branches locally

The first complete direct comparison on the one-read 52M model covers 168 starting histories across the five tasks. Count each once per arm. No clean statistical comparison follows from pooling them. They vary in length and reuse case material.

| First seed | Correct real change | Correct discussion | Adopted discussed idea | All four later answers | Whole exchange |
|---|---|---|---|---|---|
| Previous | 37 | 111 | 18 | 8 | 8 |
| Paired lessons | 90 | 78 | 45 | 25 | 24 |
| Additional term | 99 | 81 | 43 | 32 | 28 |

[Private replay builder](hinge_turns.py) verifies the recorded questions, answer files, settings and scores before writing a local page. It displays the actual reply with its expected value underneath. Nothing is resampled. The earlier and competing courses are both present. [Replay check](hinge_turns_check.py) exercised all 504 histories and 3,528 utterances without any live window. A later volume can cover more seeds once completed. The separate [long-draft viewer](hinge_reader.py) needs all eight training arms and all three source scans for each selected seed. A HINGE-only match on a parent draft is a comparison to a later course the model had not seen. Do not attribute that overlap to past exposure.

```powershell
& $py -I -B -u hinge_turns.py $h change_or_idea --arms onceballadlarge --seeds 1
& $py -I -B -u hinge_turns_check.py $h change_or_idea
# After all first-seed drafts and source comparisons exist
& $py -I -B -u hinge_reader.py $h hinge_stories_1 --seeds 1
```

## Complete first-seed comparison of choices

[All five question groups](metrics/hinge_intents.csv) · [Comparison](metrics/hinge_changed.csv). Each entry is untouched parent, paired practice, then identical paired practice with a contrast term. These figures pool 168 partly related histories per fit solely to show the trade-off. Use the registered per-panel tests for decisions.

| Seed 1 | Actual update right | Took up an idea that was only discussed | Four later replies right | Entire exchange right |
|---|---|---|---|---|
| 52M one read | 37, 90, 99 | 18, 45, 43 | 8, 25, 32 | 8, 24, 28 |
| 52M bare | 39, 78, 83 | 24, 45, 42 | 6, 22, 26 | 6, 21, 21 |
| Small circuit | 11, 65, 63 | 8, 19, 18 | 0, 16, 16 | 0, 12, 12 |
| Small residual GRU | 11, 44, 45 | 4, 7, 9 | 0, 2, 2 | 0, 2, 2 |

The extra loss bought four more full histories in just one of four first-seed comparisons. The much larger gain in accepting actual changes comes with more false changes. Smaller bodies show the same direction of difficulty. No broad claim or promotion from one seed.

## First-seed drafts and the repeated text check

All twelve first-seed model/course combinations have results and verified draft comparisons. They repeat 48 requests. The two long sets comprise 24 requests per fit. [First and second sets](metrics/hinge_stories.csv) • [decisions](metrics/hinge_decisions.csv) • [added contrast](metrics/hinge_contrasts.csv).

| Body | Long drafts that reached 1,200 and ended, parent / plain / rival out of 24 | Named lead late | Object answers correct | Long visits including the phrase limit |
|---|---|---|---|---|
| 52M one read | 8 / 14 / 12 | 0 / 8 / 4 | 16 / 19 / 20 | 0 / 0 / 0 |
| 52M bare | 8 / 15 / 13 | 3 / 7 / 4 | 19 / 22 / 23 | 0 / 0 / 0 |
| Small circuit | 1 / 2 / 4 | 0 / 0 / 0 | 4 / 11 / 8 | 0 / 0 / 0 |
| Small residual GRU | 1 / 0 / 2 | 0 / 0 / 0 | 0 / 5 / 5 | 0 / 0 / 0 |

Across these repeated trials, 82 of 288 long requests reached 1,200 words, 80 reached that length and stopped. Three satisfied the content and answer requirements before checking source overlap. All three failed the strict limit. No long history in the second set passed even before the source rule. Extra paired lessons often increased length without delivering the whole request.

The private [reader](hinge_reader.py) checked all 576 drafts and 5,760 recorded responses. Its 12 accepted entries were short stories on the original questions. An independent [check of the dialogue viewer](hinge_turns_check.py) reproduced 2,016 paired histories, 14,112 replies and 136 full successes across the other five tests. The long and short writer counts do not enter this last number. These are interim development results. No fresh case has been added after looking at the scores.

```powershell
& $py -I -B -u hinge_turns.py $h hinge_choices_1 --seeds 1
& $py -I -B -u hinge_turns_check.py $h hinge_choices_1
& $py -I -B -u hinge_reader.py $h hinge_stories_1 --seeds 1
& $py -I -B -u hinge_reader_check.py $h hinge_stories_1
```

## Second seed • writing at 52M

[Recount](metrics/hinge_stories.csv) of the first and transfer long panels together. Each version receives the same 24 requests. The first number below is the count of replies reaching 1,200 words **and ending**. The second is the later object answer. An answer can be correct even for an inadequate draft.

| Parent | Unchanged | Standard lesson | Rival lesson |
|---|---|---|---|
| Bare | 7 / 21 | 10 / 20 | 10 / 22 |
| One read | 8 / 17 | 5 / 20 | 8 / 20 |

Forty-eight of those 144 attempts reached 1,200 words and stopped. Zero met the combined content and follow-up requirements. None therefore reached the strict criterion even before checking for repeated passages. The two parent histories and different lesson arms are not independent samples. Other model sizes and third-seed figures have separate rows.

## Complete 52M comparison across three seeds

The count unit is a trial on a request, with repeated requests across fits. Two 52M parents each get the original condition, ordinary continuation practice and rival practice. Each gets 12 first requests and 12 transfer requests. A request has a separate short sibling. This recount covers the 432 long attempts and keeps the 432 short siblings separate. The two small models are separate rows. Rebuild with `python -I -B narrator.py` after refreshing the three seed files.

| Seed | Set | Trials | ≥1,200 and stopped | Also diverse | Also cleared overlap | Also kept required people and objects | All eight subsequent answers | Complete before overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Primary | 72 | 37 | 34 | 0 | 0 | 14 | 3 |
| 2 | Primary | 72 | 22 | 20 | 0 | 0 | 26 | 0 |
| 3 | Primary | 72 | 29 | 26 | 0 | 0 | 14 | 2 |
| 1 | Transfer | 72 | 33 | 29 | 3 | 0 | 0 | 0 |
| 2 | Transfer | 72 | 26 | 24 | 0 | 0 | 0 | 0 |
| 3 | Transfer | 72 | 29 | 26 | 0 | 0 | 0 | 0 |

The last two columns are independent counts. Of 176 drafts that ran long enough and stopped, 159 also had a four-word variety score of at least 0.90. Of those, three had no matched run of 32 or more words and at most 15% of words covered by matched eight-word spans in the combined comparison. None of those three also satisfied the character and object checks. For the strongest [transfer example](metrics/paired_narrator_transfer_reading.csv), 1,288 words and a longest match of 22 coexisted with a missing early signature and 4/8 later answers. No evidence here for general original long-form authorship. Overlap in the joint reference can include later or common material. It cannot establish which training sample caused an individual answer.

[First requests](metrics/paired_narrator_primary.csv) · [Transfer](metrics/paired_narrator_transfer.csv) · [Receipts](metrics/paired_narrator_receipts.csv) · [Trace grader](narrator.py)
