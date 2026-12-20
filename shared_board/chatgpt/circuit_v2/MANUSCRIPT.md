# Can the conversation continue after writing in another window?

This is an isolated synthetic desktop. A **visit** has to succeed at several distinct requests, including some where acting would be wrong. An answer that fills the page without doing the requested job fails. A long answer from the direct language port is measured separately.

## What can be seen

The inherited HALO motor body and one selected language extension act together. This is a development adapter with substantial assistance. The visible owner field has a known grid, font repertoire and timing. There are two synthetic panes, a launcher, an optical mode signal, a character echo band and parity. There are hard-coded letter contacts and a fixed tokenizer inside the reader. The simulation can accept Tab, Enter and Escape. The host never opens a requested surface or inserts the answer on the actor's behalf. [Events](bookmark_trial.py) are graded separately from intended contacts. This setup cannot demonstrate an unmarked desktop, free focus, Windows, a native text editor, arbitrary fonts or general conversation.

The [harness](manuscript_trial.py) extends the length allowed in [SCRAPBOOK](scrap_trial.py). At any moment at most 128 characters from the open document are on view. There is no scroll, transcript search, clipboard, future text, choice of destination supplied as a signal, or hidden string retrieval. The writer acts greedily. The long request has a ceiling of 4,096 pieces and 42,000 ticks. Other turns have 640 ticks. No enforced minimum. All physical responses arise from attempted keys. A repeated character needs a new key edge.

The eight [topics](manuscript_cases.py) comprise four paired worlds, not eight independent samples of English. Begin from the same state to try five different instructions. The short and long writing branches each have a subsequent sum and four readbacks. One readback uses the actual draft. The next exchanges the notes between paired worlds. Two more empty or cover the page. Ask for the last word without including that word. A blank answer or approved statement of ignorance can count in an unreadable control. A real read requires routing through the page and a return to chat. Identical ending words in a pair fail to establish dependence on what the page says. Preserve failures of the first story even when a later question succeeds. Only the supervisor may exchange, blank, or conceal pages and fork histories. A restart check compares ten ticks on a restored branch.

Require at least 6 of 8 complete cases per seed. A long story must have at least 1,200 words, the requested name and item present also after word 900, at least 90% distinct four-word sequences and a stop. Two sentences with the right name and object, one relevant question, the right numbers, physical stillness when asked, routing, all readbacks, echo and clean physical execution matter too. This mechanical development screen cannot grade originality, style or a satisfying ending. The [grader](manuscript_scores.py) includes first failures, hypotheses and blocked attempts. See [summary](metrics/manuscript.csv), [per task](metrics/manuscript_turns.csv), [histories](metrics/manuscript_history.csv) and the [wording check](metrics/manuscript_inventory.csv).

## Experiments and surviving problems

* SCRAPBOOK completed 32/32 familiar structured visits per seed on its own and exchanged documents. The simpler PAGEBASE matched that result. Covering the exchanged document removed the advantage. The separate copy request failed on all three SCRAPBOOK fits. Their wrong-field attempts across the broader [instrument](metrics/books_document_companions.csv) were 643 / 362 / 0. None passed the complete screen. PAGEBASE 1 got 240/256 on the older simulated [placement](metrics/pad_results.csv). It read all eight new long requests and reached Notes just twice. Its longest text in Notes on that test was 19 words. The same model can perform well on a tiny language format and fail on longer instructions.
* The [independent 52M course](STORY_REPLY.md) includes different stories. In seed order BALLAD wrote 1,375 / 39 / 1,209 words on the first direct test, STANZA 2,752 / 1,100 / 413, and CADENZA 1,036 / 19 / 1,120. STANZA 1 ran into the limit. Neither long BALLAD answer supplied all three names or details, and none of nine met even the numeric screen. On the 320 reworded requests CADENZA 3 had 19 unsafe promises among 64 denials. These are words without a device attached. [Scores](metrics/books_scores.csv), [rewordings](metrics/books_requests.csv), [training](metrics/books_training.csv).
* PAGECLOCK addresses an integration problem. SLATE resets the plan around navigation commands, and the old answer clock can advance while reading the visible document. QUARTZ reuses the same phase voltages to preserve the plan through key and observation contacts and count only output pieces. No added state or labels. In the first 4,096 DISPATCH contacts per seeded stream sample, direct erasures went from 27 / 27 / 32 to zero, and discrepancies in the age signal from 88 / 209 / 345 to zero. [Audit](pageclock_audit.py). This only verifies the integrator. It makes no prediction of better writing by itself.
* REBIND and BINDERY both start from the finished QUARTZ export for that seed. Both run the same optimizer on the same rules. REBIND continues DISPATCH. BINDERY changes both the narrative and mixed practice, leaving five of sixteen streams unchanged. Treat a difference as a difference in the combined curriculum. The [joint scorer](pageclock_scores.py) accepts only grouped results for the same seed and checkpoint. Unfinished arms receive no verdict. The earlier [ledger](LEDGER.md) specifies the numerical gates.

## Practice provenance

Use the previous [books inventory](BOOKS.md), [new source screen](STORY_REPLY.md) and [shelf split](book_shelves.py). Keep source files and the numerical training archive outside Git. Exclude shortrequest because its author group cannot be reliably aligned to the held shelf. Filter full visits. Remove the leading system turn, avoid private contacts, and use ordinary instruction and reply fields. The [continuity filter](bindery_scenes.py) selected 1,534 chapters and 1,759 training scenes with a repeated name and a concrete mention, 5,166,257 whitespace words in those passages. Remapping a proper name is a practice transformation. A credit or an unchanged token sequence does not prove no overlap through other variants. No raw prose goes in this repository.

Two narrative parts gave 2,560 visits containing 2,301 acted writing trajectories, 254 multi-turn examples and 5 further modern examples. The remaining three parts gave 289,792 visits, including 249,854 with screen input. Practice included addition, transfer, discussion, corrections, changes of mind, exact copy, visible replacement of notes, waiting and wholly different tasks from prior courses. The labels include demonstrations of the physical navigation sequence, visual mode and pre-rendered visible content. No label for the operation enters the deployed transition. The practice reader exposes a page only after the action making that page visible. Existing material is reused and no independence is claimed between lessons. All counts are before wrapping the training streams.

| Part | Contacts | Visits | SHA-256 |
|---|---:|---:|---|
| volumes_000 | 3,370,616 | 1,280 | 887cd11ee4769744bb4f2d2fd8e6946b6bcf64b6442ad7f1d7f86a6859396584 |
| volumes_001 | 3,377,138 | 1,280 | 28d958bf2ed4e64b94db01a1c8b34399f9afb0ebf0c2e818204af6dce5269769 |
| errands_000 | 6,000,347 | 96,512 | 577a292fda93695c79a47308866ab8fcff6db95c0b37b359b0f35ae39f226d72 |
| errands_001 | 6,007,297 | 96,768 | 0033a92107e8970848cd24dffb4051ca3a6ae1d7384f39375597c8ad0ea49e1c |
| errands_002 | 6,001,774 | 96,512 | 2fa4dcfeccec1a55bf2d934a23c5eb66b33e0bcb68497cdabaf4b6953f910869 |

## Reproduction

Start in this directory. Use an unused private output area, one CPU thread on local scorers and the [earlier setup](STORY_REPLY.md). Set `$data` to the prepared private edition, `$parent` to the appropriate verified flat model file and `$proof`, `$run` to fresh private directories. Use the [archived program packet](program_archive.py) matching the fit, `quartztrain` or `binderytrain`. Use seed 1 for the short proof. Repeat with 2 and 3 starting from zero without the restart flags. The proof compares all 40,960 predictions in updates 101–110.

```powershell
python -I -B bindery_scenes.py
python -I -B book_bindery.py volumes errands
python -I -B bindery_verify.py
python -I -B overlap_text.py volumes errands
python -I -B manuscript_overlap.py chat fiction salon ballads pages dispatch volumes errands
python -I -B book_pack.py editionbindery --data-only --ends 0 2 3 --pad --bookmark --scrap --dispatch --bindery
$sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLowerInvariant()
$common = @('--device','cuda','--size','small','--kind','quartz','--seed','1','--initial',$parent,'--origin',$sha,
            '--pad','--bookmark','--scrap','--dispatch','--parts','3,2,3','--brief','--answers',
            '--interval','1000','--stop','3','--data',$data)
$course = @('--peak','0.0002','--target','16000','--save','8000','--bindery')
python -I -B book_train.py @common @course --through 110 --out $proof
python -I -B book_train.py @common @course --through 16000 --out $run --resume (Join-Path $proof 'u000100.pt') --proof (Join-Path $proof 'proof.json')
```

For REBIND omit `--bindery`. For SLATE and QUARTZ use PROSE as the parent, `--kind slate` or `--kind quartz`, the unchanged DISPATCH parts, peak .00036, target and final through 12000, save 6000. Exact selection on the original development statistics is fixed at three misses, no favourable restart. With the verified exports and completion records installed in the private experimental directory, examples for individual trials follow. All scorers use the complete history available at their cutoff.

```powershell
python -I -B manuscript_trial.py scrapbookbase1
python -I -B manuscript_scores.py
python -I -B pageclock_pad.py pagebase 1
python -I -B pad_scores.py
python -I -B courier_trial.py dispatchbase1
python -I -B courier_scores.py
foreach ($task in @('control','own','loaded','margin','bookmark')) {
    python -I -B scrap_trial.py scrapbookbase1 $task
}
python -I -B scrap_scores.py
python -I -B report.py
```

## EVEN • identical inputs can appear to have a preference

DUTY supplied some identical options. One 4090 evaluation of HULL gave 26 apparent strict wins among 64 such ties, while the comparison had no different answer in those pairs. The [recount](duty_scores.py) retains the raw number and labels that comparison invalid. It gives no credit to a rounding difference. The original predictions and thresholds stand.

EVEN evaluates the same frozen parameters with several duplicate placements, including separated and adjacent pairs, on local CPU and CUDA. Each seed has two recurrent controls plus SKIFF, HULL and MOOR. On seed 1 CPU all five were exact. On CUDA HULL had 268 nonidentical comparisons among 896 duplicate scores. Peak logit drift was 0.00000763 and the number of changed greedy decisions was **zero**. The other four passed the exact duplicate check on both devices. A rounded pseudo-preference can coexist with identical behaviour. See [per-device results](metrics/books_even.csv) and [individual comparisons](metrics/books_even_batch.csv). This is a numerical control and gives no language credit.

```powershell
foreach ($i in 1,2,3) {
    foreach ($d in "cpu","cuda") {
        & $py -I -B even_run.py $h "hullbase$i" "skiffbase$i" "moorbase$i" "equalgru$i" "equalres$i" --device $d
    }
}
& $py -I -B even_scores.py
```

## Competition and arithmetic repeatability

[MOOR](metrics/books_moor.csv) was compared with a short recent-history bank (SKIFF) and a larger one (HULL). Every fit of all three methods got zero complete pairs at short, middle and long distances. They also completed no six-turn FIRESIDE visit. The [six comparisons](metrics/books_moor_pairs.csv) all failed. Some fits reached the plateau criterion sooner than others. The table explicitly identifies matched stopping points.

[EVEN](metrics/books_even.csv) repeated identical evidence to check whether tiny numerical differences could be mistaken for context use. All CPU checks and all 896 greedy decisions per fit on both devices agreed. On the local GPU, HULL gave 268 / 284 / 294 strict differences despite identical inputs. Largest deviation in a logit was 0.00000954. The numerical tolerance passed and exact repetition on those GPU scores failed. Do not count a preference based on those near ties as a new reasoning result.

## Recovery of the remaining manuscript and pad evaluations

Replayed the missing trials locally from the existing weights. No repeat training. The [twenty-one paired writing records](metrics/manuscript.csv) cover seven earlier approaches across the three seeds with eight prompts per fit. The same eight topics recur. None produced a qualifying long story, a completed long visit or a full visit across requests. These are the earlier manuscript criteria and the earlier simulated application. The later 52M language exams have different histories, scoring and limits.

| Fit | Short stories | Short read | Complete short visits | Longest output in words | Wrong events in manuscript | Held inputs |
| --- | --- | --- | --- | --- | --- | --- |
| REBIND | 3 / 2 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 14 / 15 | 928 / 1,212 / 1,214 | 0 / 0 / 0 |
| BINDERY | 7 / 6 / 8 | 8 / 5 / 8 | 3 / 2 / 7 | 3,413 / 3,660 / 3,513 | 137 / 2,292 / 0 | 0 / 1 / 0 |

The [checkpoint comparison](metrics/pageclock_matched.csv) records unequal training stops on all three BINDERY comparisons. Practice changed in more than one stream. The [per-task trials](metrics/pageclock_trials.csv) record wrong-field and held events, including a held input on QUARTZ seed 2. Only QUARTZ seed 3 cleared the retention test. None of six comparisons met the combined improvement test. Word count alone would give a misleading impression here.

These are the thirteen remaining pairs that were requested for recovery. Existing records were left intact. Run on a private root containing the original matching fits. Already completed histories are read from their existing receipts during scoring.

```powershell
$names = @('dispatchlinkbase3')
foreach ($seed in 1,2,3) {
    foreach ($kind in 'slate','quartz','rebind','bindery') {
        $names += $kind + 'base' + $seed
    }
}
foreach ($name in $names) {
    $kind = $name.Substring(0,$name.Length-5)
    $seed = $name.Substring($name.Length-1)
    if (-not (Test-Path -LiteralPath (Join-Path $h "v2manuscript_$name"))) {
        python -I -B -u manuscript_trial.py $name
    }
    if (-not (Test-Path -LiteralPath (Join-Path $h "v2backpage${kind}basefull$seed"))) {
        python -I -B -u pageclock_pad.py $kind $seed
    }
}
python -I -B report.py
```

Across the full [21-fit table](metrics/manuscript.csv), the held-input column sums to five. It records one in DISPATCHLINK seed 1, one each in BINDERY and QUARTZ seed 2, and two in SCRAPBOOK seed 2. These are simulated events. No real input was issued.
