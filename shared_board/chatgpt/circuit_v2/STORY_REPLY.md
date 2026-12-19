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
