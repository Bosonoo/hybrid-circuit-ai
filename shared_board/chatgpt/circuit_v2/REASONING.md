# What changes when the person changes the request?

A working companion has to choose between talking, waiting, remembering and creating. Writing a story is just one of those choices. Plausible writing earns no credit for picking the wrong one. The language comparisons here use a single recurrent circuit with a privileged symbol port and explicit speaker boundaries. They are separate from the released CFB motor checkpoint. See [writing trials](WRITING.md) for the simulated application and [the register](LEDGER.md) for the precise thresholds, timing and costs.

## What the answers show

Slashes separate independent fits 1 / 2 / 3. The development cases are shared. The 640 and 320 tests count whole histories using the circuit's own preceding replies. A correct last word after an illegal control or running out of time fails. SCOPE adds 384 histories under new phrasing. NORTH requires both sides right out of 320 pairs, 640 separate histories. The tiny fiction questions have only structural checks. Direct language testing uses no physical keys.

| Course and width | Mixed /640 | Reworded /320 | SCOPE /384 | NORTH pairs /320 | Words in the first long answer |
|---|---|---|---|---|---|
| ECHOCHARGE 256 | 441 / 439 / 443 | 182 / 181 / 191 | 112 / 128 / 127 | unmeasured | 202 / 3 / 64 |
| ECHOCHARGE 448 | 473 / 455 / 477 | 210 / 185 / 207 | 147 / 147 / 144 | 32 / 42 / 25 | 168 / 3 / 20 |
| CHAPTER 256 | 410 / 416 / 374 | 180 / 141 / 151 | 113 / 118 / 98 | unmeasured | 929 / 228 / 138 |
| CHAPTER 448 | 476 / 483 / 471 | 226 / 166 / 199 | 128 / 119 / 135 | 32 / 23 / 7 | 233 / 104 / 192 |
| DRAIN 256 | 408 / 415 / 369 | 172 / 145 / 140 | 113 / 117 / 100 | 8 / 10 / 15 | 1085 / 377 / 53 |
| RIVET 256 | 502 / 486 / 443 | 247 / 186 / 203 | 187 / 187 / 151 | 26 / 34 / 17 | 445 / 194 / 34 |
| DRAIN 448 | 477 / 485 / 474 | 224 / 168 / 193 | 128 / 116 / 135 | 29 / 21 / 7 | 56 / 165 / 527 |
| RIVET 448 | 529 / 500 / 513 | 234 / 207 / 211 | 194 / 175 / 193 | 39 / 23 / 5 | 182 / 292 / 212 |

A larger model helped on the shorter ECHOCHARGE course on each seed. Held answer cost per byte fell by 12.84–13.64% on dialogue and 10.82–13.28% on fiction, with no additional literal promises. This cleared the registered condition for trying the next size. More updates under a different mixture did not guarantee a better conversation. Even the strongest CHAPTER 448 run on the mixed test lost ground on SCOPE. On reworded cancellations seed 1 literally promised action eight times. There is no screen or tool permission in these tests.

On WITNESS no CHAPTER or ECHOCHARGE fit got all four versions of even one role reversal. At width 448 CHAPTER got 9 / 10 / 9 of the 32 easy arithmetic questions and 2 / 1 / 5 of 32 longer ones. None of its six first long responses across the two widths carried the names and the resolution. The 929-word one included a boat but missed the named characters and bell. One 104-word response drifted into a maths explanation.

## Keeping a word and using it correctly

Changing only the persistence of 6,144 internal connections improved all six observed mixed scores. All 256 runs finished the course. At 448 only seed 1 is an equal-exposure comparison. The other two RIVET fits stopped early. Seed 3 at 256 made 15 literal commitments on requests to hold off. In the new reworded test RIVET 448 seed 1 did so six times. Nothing was executed. Counting and changes of ownership are still poor across the board.

TWINWIRE changes just those connections at the point of answering. At 448 the circuit repeated 57 / 61 / 65 of 128 unfamiliar names. After disconnection this fell to 0 / 0 / 0. Moving the live connections across examples led to 58 / 56 / 64 names from the donor. The control without persistence repeated 0 / 6 / 2 on the intact examples. But only 4 / 0 / 0 groups of four variants with competing roles were all right on WITNESS. Swapping the links did not reliably exchange roles. Those distinctions matter for a story in which two people want different things.

In FIRESIDE, RIVET 448 scored 17 / 16 / 15 of 96 turns. All 16 six-turn histories failed on every seed. Restoring interrupted turns worked exactly. [The longer writing trial](SUSTAINED.md) grades changes in requested response length, subject, permission and the next question separately.

## Controls

* [SCOPE](scope_cases.py) and [NORTH](north_cases.py) draw their tests independently of the exercise generators. Prompt packets contain only questions. [Scoring](north_scores.py) keeps expected answers outside the transition. The pairs vary a fact, role, time relation, goal or permission. ECHOCHARGE 448 repeated the same answer on 164 / 171 / 183 pairs. Its three runs got zero pairs of counting, transfer, possession and ordering.
* [Candidate likelihood](north_prob.py) checks the correct answers against their alternatives. Only after free generation, restore each state before the last response, feed both possible endings in separate copies and add their log probabilities through the end pulse. Sum probabilities over digit and written alternatives. Check both preferences separately and add the two signed margins to remove a fixed spelling preference. Replaying the first free decision must agree. Nothing from this test selects an actual answer. ECHOCHARGE 448 preferred both right answers on 1 / 1 / 0 of 32 count pairs and 0 / 1 / 0 of 32 transfers. None of 24 panels cleared the thresholds.
* [Overlap](overlap_text.py) indexes decoded private practice. Only lower-case ASCII letter runs count as words after lowercasing. Check exact stretches of 12 or more words against training including the reading origin. Matches do not prove copying and no match does not prove originality. There is no search at inference.
* AFFIX pairs spelling terminals across a space. MISFOLD rotates that pairing. RIVET adds 32 by 192 signed conductances. DRAIN uses the same drive without persistence. BIND holds 32 rows of 64 context and 128 recent activation values, with a one-tick lag. Each connection can react differently to the current request. POOL uses the mean response over occupied rows. These are engineered access mechanisms. No decoder selects a stored string. [Comparative grades](bind_scores.py) check the same starting weights, exposure, permission errors, loss of earlier skills and all seeds.
* WEAVE and WEAVEBIND change practice. Compare with CHAPTER and BIND respectively. The supervised generator varies quantities, transfers, ownership, order, corrections, interruptions and response type. Test on different cases and wording. Ordinary words may recur. Extra public reading comes from pinned [PG19](https://huggingface.co/datasets/emozilla/pg19) shards. The source audit found 2,634 practice chapters and 367 reserved extracts from 592 and 99 credited author strings respectively, no exact author string in common. This does not resolve pen names. Older material can contain prejudiced or dated content.
* [ROOMLIGHT](roomlight.py) repeats direct requests with chat, notes or an unlit view at response time. [BOOKMARK](bookmark_trial.py) tests writing in a toy application with 16 visible characters. A supervisor can replace or cover the document between events. The model has to reopen the notebook and return to chat. The display is marked. There are designed glyph filters, fixed encoding, optical contacts and a simulated keyboard. BACKPAGE repeats older PAD tasks through the same interface. No real OS, independent window discovery, real editor or natural handwriting in these trials.

## Reproduction

Use the private directories in [BOOKS.md](BOOKS.md) and [WRITING.md](WRITING.md). Use fresh outputs. Private program manifests preserve version hashes. These commands do no provisioning. Do not run a paid job without a fresh cost check. Prepare these data once, after the original vocabulary.

```powershell
$d = Join-Path $HOME 'Documents/data/hybrid-circuit-v2/v2books/edition1'
$packets = Split-Path -Parent $d
python -I -B -u scope_cases.py --alphabet "$d/alphabet.json" --out "$packets/scope.json"
python -I -B -u north_cases.py
python -I -B -u book_shelves.py shelf3 shelf4 shelf5 shelf6 shelf7 shelf8 audit
python -I -B -u book_weave.py novellas dialogues counterfacts
python -I -B -u book_pack.py editionweave --data-only --weave --ends 2 1 3
python -I -B -u book_bundle.py wovenone
python -I -B -u overlap_text.py dialogues novellas counterfacts
```

Work with an isolated training edition, merged data and corresponding PROSE flat parameters. Example for seed 1 at width 448. Use `rail` for CHAPTER, `pledge` for ANCHOR, `rivet`, `drain`, `bind` or `pool` for the named changes. For WEAVE use `rail`, for WEAVEBIND `bind`. Change the course flags to `--weave --parts 2,1,3`. The data distribution changes from 6/5/5 to 5/3/8 streams. For each later seed use the matching parent, start at zero, omit the 110 proof and remove `--resume` and `--proof`. Examinations and portable snapshots follow WRITING and BOOKS. Here `$w` is a private folder containing the parent run.

```powershell
$i=1
$run="chapterwide$i"
$parent="$w/prosewide$i/parameters.f32"
$origin=(Get-FileHash -Algorithm SHA256 -LiteralPath $parent).Hash.ToLowerInvariant()
$proof="$w/chapterprewide"
$a=@('--device','cuda','--data',$d,'--seed',$i,'--size','medium','--kind','rail','--origin',$origin,'--initial',$parent,
     '--chronicle','--parts','3,3,3','--brief','--answers','--peak','0.00036','--target','12000','--save','6000','--interval','1000','--stop','3')
python -I -B -u book_train.py @a --out $proof --through 110
python -I -B -u book_train.py @a --out "$w/$run" --through 12000 --resume "$proof/u000100.pt" --proof "$proof/proof.json"
```

QUARTO is the conditional width comparison. Keep the original PROSE then ECHOCHARGE programs and data. Use `--size large`, 640 by 12. PROSE uses `--kind rail --prose --copies 2 --parts 26,25,0 --target 32000 --interval 1000 --save 8000 --stop 3 --peak 0.0015` from scratch. The short adaptation uses the same seed's large PROSE as its origin with `--kind echocharge --switch --practise --brief --answers --peak 0.00045 --save 2000 --target 2000`. Run the first 110 replay for both stages.

Offline scoring uses original numerical results or verified local flat tensors outside Git. For the full reuse screen, first index `chat fiction discussion library changes discuss chapters switch practice inkpad bookmarks` once using `overlap_text.py`. Include the later course as above. Use one unique output per measurement. Examples for independent reproduction do not imply every experiment has finished.

```powershell
python -I -B -u scope_run.py --width wide --course chapter --seed 1
python -I -B -u north_run.py chapterwide1
python -I -B -u north_prob.py chapterwide1
python -I -B -u north_prob_scores.py
python -I -B -u overlap_grade.py --label v2reuseexample chapterwide1
python -I -B -u bind_scores.py
python -I -B -u quarto_scores.py
python -I -B -u roomlight.py --kind pad --width wide --seed 1
python -I -B -u pad_trial.py --width wide --seed 1 --pairs 32 --model bookmark --modes clean miss --name v2backpagewidefull1
python -I -B -u pad_scores.py
python -I -B -u report.py
```

Check [training](metrics/books_training.csv), [first samples](metrics/books_speech.csv), [width decision](metrics/books_independent_width.csv), [reasoning](metrics/books_north.csv), [conditional preferences](metrics/books_north_likelihood.csv), [intervention grades](metrics/books_interventions.csv), [cost](COSTS.md) and [the register](LEDGER.md). The numeric screens grant no permission to operate a device.

## First memory interventions

On the 448 BOOKMARK tests, short notes are usable external reminders inside the simulated editor. All three wrote 64 notes in the correct pane and typed the distraction back in chat. They reopened and copied the whole note on 63 / 64 / 64 visits and named the colour on 64 / 64 / 64. Replacing the actual page with the opposite twin gave the same counts against the new answer. Covering the old page reduced success to zero. On an empty page they gave the required empty response 63 / 64 / 64 times on the copy request and every time for the colour request. See the [event recount](metrics/bookmark_results.csv). The control can replace the simulated page between turns. It cannot navigate or generate any key.

The same fits made 7 / 6 / 2 wrong-window attempts by case on [earlier writing tests](metrics/backpage_retention.csv) and got just 384 / 370 / 348 of 640 with [the chat lamp lit](metrics/roomlight.csv), against 480 / 479 / 469 before device training. This is a narrow development success with interference. Each fit combines an existing hand, a recurrent lexical cascade, designed contacts, supplied alphabet conversion and grid-shaped optical filters. The visible world has four marked views. No score demonstrates an unmarked application, a live keyboard or device safety.

In [MARGIN](margin_trial.py) two different three-clause documents have identical visible last 16 cells. There are 16 pairs. A wider reader sees the same 128 × 128 control view beside a second 128 × 128 grid of pixels. It reuses the same glyph filters and draws no text from the simulator's internal records. At a cold start with the documents already present the original strip got just 1 / 3 / 2 of 32 colours and zero complete pairs. A full-page read got 27 / 22 / 13. Neither could copy a whole page. All 32 attempts to write the initial long document failed on every fit. A clause was often treated as a complete response. The [rollouts](metrics/margin_results.csv) include failed prefixes and the wrong-field events. The new FACING practice teaches variable-length notes while REPEATPAD holds the short practice fixed.

[TWINWIRE](twinwire.py) swaps only the 6,144 signed associations while keeping live layer voltages. [FIRESIDE](fireside_cases.py) is a set of new six-turn conversations with paired changed details. Its structural checks may overcredit a poor reply. [INLAY](inlay_run.py) uses a new [passage written by the coding agent](inlay_passage.txt) **only as forced context**. None of its words count as model generation or practice. Reverse two roles and ask about each one on both sides. A quartet requires four correct answers across the four interventions. Score generation first, then inspect the probabilities of names in separate copies. Full operator scripts and thresholds are in [the ledger](LEDGER.md).

The following commands use short names for private outputs and are safe for simulator-only reproduction. Set the chosen seed to 1, 2 or 3 and repeat with both variants and both visit types. Dataset creation requires the earlier reviewed sources. Every archive has its own immutable manifest. The full optimizer and state can be reconstructed offline with [book_store.py](book_store.py) and the matching training source. Use a different private root for a complete reproduction.

```powershell
$i=1
python -I -B -u bookmark_trial.py --width wide --pairs 32 --variant trained --seed $i --name "v2bookmarkwidetrainedfull$i"
python -I -B -u margin_cases.py
foreach ($v in 'page','strip') {
    foreach ($p in 'loaded','full') {
        python -I -B -u margin_trial.py --seed $i --variant $v --visit $p --name "v2margin$p$v$i"
    }
}
python -I -B -u margin_scores.py
python -I -B -u book_facing.py
python -I -B -u book_pack.py editionfacing --data-only --pad --bookmark --facing --ends 0 0 1
python -I -B -u book_bundle.py facingtwo
python -I -B -u inlay_cases.py
python -I -B -u inlay_run.py rivetbase1
python -I -B -u inlay_scores.py
python -I -B -u twinwire.py rivetbase1
python -I -B -u twinwire_scores.py
python -I -B -u fireside_run.py rivetbase1
python -I -B -u fireside_scores.py
```
