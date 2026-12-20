# A story is one possible reply

These studies separate predicting words, following a request, keeping the topic, and reading a document back. [Dated registers](LEDGER.md) hold predictions, costs, failures, definitions and per-seed results. [Source data](BOOKS.md), [task changes](REQUESTS.md) and [restoring training code](AUTHOR.md) give the parent procedures. The simulated keyboard and direct text measurements remain separate. No Windows input or access to a user's documents was involved.

## A longer reading course

[MARATHON](metrics/books_marathon.csv) and [SPEECH](metrics/books_duration.csv) use the schedules in REQUESTS. On three 18M circuits the longer course improved next-piece prediction on chat and fiction. After 2,000 updates of practice answering, the changed circuits got 235, 238 and 199 of 320 fresh requests right. The shorter course gave 210, 185 and 207. The third result fell. On [broader questions](metrics/books_scope.csv) they gained 7, 10 and 14 of 384. They completed none of the [multi-turn visits](metrics/books_fireside.csv). This misses the registered target. Comparisons at 52M require their own results.

## Check the actual text

[PLOT](plot_scores.py) reuses first VELLUM responses without extra search or sampling. It records [each topic](metrics/books_plot_topics.csv), [sections of the text](metrics/books_plot_bands.csv) and [totals](metrics/books_plot.csv). The first 22 fits generated 264 long and short comparisons on twelve recurring topics. Ten **long replies** ended, had at least 1,200 words and met the four-gram variety rule. Their short counterparts have separate requirements. Eight of the ten mentioned the requested name, three the requested item and just two both. Five mentioned the name after word 900. None mentioned the item after word 600. Three answered the follow-up with the right name. No example passed the combined late-return and follow-up test. Exact words miss paraphrases. A repeated word need not be used meaningfully.

[PROP](prop_cases.py) changes one object while holding the rest of a long request fixed. Two versions use the same random draws. The circuit gets one attempt per version and a question about the requested object. [Scoring](prop_scores.py) requires the correct item without its alternative. There are separate checks for late use, length, repetition, protagonist, stopping, follow-up and restart. Each of its eight unfamiliar protagonist names was checked against practice. It is a development set.

## Change what receives credit

SPINE and FLECK reuse GLINT parents, data, parameters, requests and evaluation. [Mark](spine_labels.py) first pieces of reply words that appeared in earlier owner messages in that visit. Exclude common instruction words. Of 42,412,720 answer contacts, 2,548,123 were marked. The [loss](book_spine.py) adds a .12 term on those pieces and .06 for a projection of 128 read currents. For the projection use only targets with both eligible times in the same reply and window. FLECK uses the ordinary prediction point, SPINE eight contacts earlier. No extra input, lookup or auxiliary generator runs at inference. This can also over-reward repetition. Compare [GLINT](book_lantern.py), FLECK and SPINE with the same exposure and report early stops. A prepared test or parent does not qualify a result.

## Read a page without losing the request

FACING's first three fits recovered all 256 old placements on each of the two key tests. There were still zero complete multi-clause copies on all seeds. [FACING results](metrics/facing_paired.csv). The simulated keyboard can land correctly on a task where the circuit still gives the wrong answer.

[SLATE](book_slate.py) trains from 5M PROSE on DISPATCH's short page, request and narrative mixture. Match the parameter and state counts. SILT pools owner and page traces, REED uses selective reads and only writes owner traces, SLATE uses selective reads from both. Generated words alone do not commit to these traces. All arms still see the page on the original path. Keep SCRAPBOOK, COURIER and general response tests. The optical path uses known glyphs, a calibrated grid, pane lamps, boundaries, Halo and keyboard voltage logic. These are supplied mechanisms. Training includes target keys and replies. The tests include empty, changed and preloaded pages. Opening a simulated page is a separate result from communicating well or using Windows.

## Replay

Use private copies of the same pinned shard editions, held packets, code versions, tokenizer and parent exports. Set `$w` to a fresh private work folder and `$d` to the staged input folder for the selected family. Restore `spinetrain` and `slatetrain` with [the program archive](program_archive.py). For FLECK and SPINE run `python -I -B spine_labels.py` and `python -I -B spine_audit.py`, check the mask digest (`408e30f8c078fd3aabb8ace7c8dfe88065e04e0c6cb0fe7726b4be9debb19ea5`), and place `marks.bin` beside the numerical training shards. Example for seed one. Repeat with each arm and a fresh output location. Seeds two and three use their own parent, seed and suffix, start at zero and omit the proof and resume options.

```powershell
$arm = 'spine'
if ($arm -in @('fleck','spine')) {
    $base = "$w/marathonwide1/parameters.f32"
    $entry = "$w/spinetrain/book_train.py"
    $type = 'wide'
    $n = 24000
    $armFlags = @('--size','medium','--kind','glint','--weave','--lantern','--spine',$arm,
                  '--parts','3,3,3','--peak','0.00032','--save','12000')
} elseif ($arm -in @('silt','reed','slate')) {
    $base = "$w/prosebase1/parameters.f32"
    $entry = "$w/slatetrain/book_train.py"
    $type = 'base'
    $n = 12000
    $armFlags = @('--size','small','--kind',$arm,'--pad','--bookmark','--scrap','--dispatch',
                  '--parts','3,2,3','--peak','0.00036','--save','6000')
} else { throw 'unknown arm' }
$sig = (Get-FileHash -Algorithm SHA256 -LiteralPath $base).Hash.ToLowerInvariant()
$fit = @('--data',$d,'--device','cuda','--seed','1','--initial',$base,'--origin',$sig,
         '--brief','--answers','--target',$n,'--interval','1000','--stop','3') + $armFlags
$pre = "$w/" + $arm + "pre" + $type
$dest = "$w/" + $arm + $type + "1"
python -I -B $entry @fit --through 110 --out $pre
python -I -B $entry @fit --through $n --out $dest --resume "$pre/u000100.pt" --proof "$pre/proof.json"
```

After the standard exams and verification of exported parameters, score the applicable study. PROP uses GLINT, FLECK and SPINE. PLOT requires stored VELLUM responses. Page trials need the original verified Halo export. Example local commands follow.

```powershell
python -I -B marathon_scores.py
python -I -B plot_scores.py
python -I -B prop_run.py glintwide1
python -I -B prop_scores.py
python -I -B spine_scores.py
foreach ($task in @('control','own','loaded','margin','bookmark')) {
    python -I -B scrap_trial.py siltbase1 $task
}
python -I -B courier_trial.py siltbase1
python -I -B scrap_scores.py
python -I -B courier_scores.py
python -I -B slate_scores.py
```

## Optional text-source audit

These three candidate sources are additional to the earlier training. The inventory alone makes no change to a checkpoint. The [reader](book_literature.py) pins revisions, paths, lengths and SHA-256. Raw files stay in the private text directory. Use `python -I -B book_literature.py --fetch shortrequest modernfiction writers` to obtain the exact files. Use `python -I -B book_paperback.py` to regenerate the [inventory](metrics/books_paperback.csv). The source names, attribution and licensing declarations come from their respective data cards.

* [Public Domain Short Fiction with Prompts](https://huggingface.co/datasets/Travis-ML/ShortStory-SFT-jsonl) supplies the detailed prompt and story. The card identifies the transcriptions as public domain and the accompanying prompts and tags as CC0.
* [Creative Writing Multiturn Enhanced](https://huggingface.co/datasets/Crownelius/Creative_Writing_Multiturn_Enhanced) declares Apache 2.0. Retain only alternating user and assistant turns following an optional leading system turn. Drop that system turn and all metadata.
* [VellumK2T Fiction SFT 01](https://huggingface.co/datasets/lemon07r/VellumK2T-Fiction-SFT-01) declares MIT. Use only ordinary instruction and output pairs. This unrelated source shares a word with the earlier VELLUM evaluation.

Normalise punctuation and spacing. Reject entire visits for disallowed material, unusual structure, existing held requests or duplicate replies. The first data cut kept 530 visits, including 361 with multiple turns. Only 98 distinct replies were between 1,200 and 2,600 words. Only 44 of the 98 had a repeated capitalised word in both the opening and closing sections. This is a rough check on usable practice, with no automatic quality or safety guarantee. No system text or hidden reasoning is used for training in this inventory. No raw examples are included in the repository.

## Results after recovering the stopped work

These are per-seed measurements from the same exports. The first seed, second and third are always in that order. A stop short of the advertised budget remains a stop.

* [CORD](metrics/books_cord_decisions.csv) let a later prediction teach the beginning over 2,048 contacts. CUTLINE carried the same forward state, detaching gradients every 256. Mixed answers changed by +30/+3/+27 of 640, the paired request test by +1/−33/−6 of 320 and SCOPE by −8/−7/+5 of 384. The grounded long and short pair count changed by +1/0/0 against a minimum of two. Only seed 1 matched the full 9,000 updates. Seed 2 ran 8,000 vs 9,000 and both arms of seed 3 stopped at 6,500. Seed 1's forced-prefix stopping signal at word 500 improved for ordinary and reversed prompts, missed on the mismatch and failed to carry through to the actual writing goal. I expected better persistence and a missed end-to-end test. Only the second expectation held consistently. The optional 52M CORD comparison is unrun.
* [SPINE](metrics/books_spine_decisions.csv) moved part of the teaching signal eight contacts earlier than FLECK. On eight [paired long prompts](metrics/books_prop.csv), FLECK preserved the intended subject on both branches in 4/3/3 pairs, SPINE 1/2/2 and GLINT 0/2/0. None kept both late references, passed both follow-ups or completed a pair. The prediction of fewer than four complete pairs held. FLECK stopped at 24/19/9 thousand updates, SPINE 11/6/4 and GLINT 5/5/6. All six contrasts missed the benefit gate.
* [SLATE](metrics/books_slate.csv) got all 32 changed-page cases in each seed and 16/16/15 verbatim pairs of 16. SILT got 13/12/16 pairs. The predicted gain failed in seed 3. [Complete COURIER sets](metrics/books_courier.csv) were 4/5/4 for SLATE, 3/4/4 for SILT and 7/4/4 for REED out of 16. On the separate page task SLATE seed 2 made 744 wrong proposals across 37 trials. It passed the practised read checks yet missed all 32 unrelated-request controls. The zeroes in the COURIER gate column are failed decisions. All [nine comparisons](metrics/books_slate_decisions.csv) had matched 12,000-update exposure. None passed.

### 52M reading, first seed

[The original record](metrics/books_endurance.csv) shows a reduction of 11.13% on dialogue and 8.31% on fiction after increasing the planned schedule from 32,000 to 128,000 updates. Both values use held answer bits per byte. After the same 2,000-step lesson, familiar answers rose from 483 to 529 of 640 and complete [other requests](metrics/books_requests.csv) from 212 to 252 of 320. The earlier 222 is [both members of a familiar pair](metrics/books_scores.csv), a separate statistic.

An interrupted 207,856,672-byte reply transfer stopped after 150,994,944 bytes. The intact reading and reply results permitted exact reproduction. The new training histories matched the old configurations and the entire parameter digests (reading `c3e7dea374ffc6cd78d51eb156c79d4e8b22ceca605482cd87026c2a1cc38247`, reply `639c3c608a67caaa468334405dbffcff1a6b350e720532b69658293eae03a69b`). Local and remote prefixes matched before completing the file. The replays used 9,096.61 and 73.42 seconds after resuming at update 100. These are the same seed and schedule. They are no extra trials. Broader testing and completion of the other seeds are separate.

### Specific and broad answers

With the recovered weights, seed 1 changed from 146 to 159 correct on 384 earlier SCOPE requests. This is a 3.39 point rise. The original 5-point requirement needs at least 20 extra answers. The model got 13. Neither model made a flagged reply on this test. The answer gain is larger on the familiar 640 and paired 320 assessments than on this separate set. The [duration scorer](marathon_scores.py) records the decision once the required measurements arrive. The first seed's local SCOPE and NORTH reruns below came after the table refresh.

On [NORTH](metrics/books_north.csv), the shorter versus longer 52M schedule gave 124 versus 182 individual passes of 640, and 32 versus 44 complete pairs of 320 on the first seed. The go or wait decision rose from 19 to 32 of 32. The rest combined fell from 13 to 12 of 288 pairs. Counting, transfer, order, repair and referring back to a note remained at zero. See [the task breakdown](metrics/books_north_tasks.csv). This does not support buying more of the same practice as a general reasoning solution.

### Timing and length are different gates

The VELLUM short response check asks for a valid ending, length 15 through 179 words and at least .90 distinct four-word runs. These are format checks. On the same two first-seed 52M answering models the shorter and longer reading schedules met this check on 2 and 10 of 12 responses. The median number of words fell from 302.5 to 21.5 for short prompts, and from 181.5 to 30 for long prompts. Neither passed the long format check on any of the twelve subjects. This does not establish that the shorter outputs answered the request well. See [the grading conditions](vellum_scores.py).

An attempt to reproduce the larger schedule for the next seed missed its time test. The 110-update weight hash matched twice. The combined estimate was 13,223.17 seconds against 13,200. The training allocation stopped before the 128,000 updates, with no new capabilities measured.
