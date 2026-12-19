# From replying to using a notebook

The owner asked for a general companion that could also write a sustained story. A finished visit would require choosing whether to act, finding an editor, writing, checking the page, following a new request and resuming the right story. A conversation count, an optical test, a well-predicted sentence and a long string of text each measure a different part. No model here has finished that visit.

## Development results so far

The [language setup](BOOKS.md) describes the two native recurrent language experiments. They have 4,983,808 and 17,898,496 learned weights before additions. The released five-million circuit is a separate baseline. Each page trial loads the lexical currents and a verified same-seed HALO sensor and motor base into one recurrent transition. Both parts are separately practised. There is a fixed symbol interface and substantial sensor and keyboard design. Page visits provide no evidence of joint end-to-end training, transfer to unmarked applications or old skill retention on the composite. There is no live OS input path here.

| Course | 5M, exact of 640 | 18M, exact of 640 | 5M, new 320 | 18M, new 320 |
|---|---|---|---|---|
| FORM | 310 / 356 / 373 | 450 / 443 / 424 | 80 / 115 / 69 | 120 / 81 / 66 |
| ANSWER | 232 / 239 / 234 | 344 / 315 / 327 | 171 / 155 / 178 | 219 / 169 / 157 |
| SWITCH | 325 / 335 / 340 | 396 / 418 / 387 | 158 / 138 / 161 | 199 / 171 / 157 |
| PRACTISE | 404 / 410 / 440 | 480 / 479 / 469 | 154 / 159 / 165 | 200 / 170 / 173 |

Order is seeds 1, 2, 3. These are short strict answers on development cases, with no device. Large gains on earlier cases can accompany losses on new ones. On both task-switch courses, seed 1 of the larger model newly promised action on three cancelled requests. The 52M condition was not satisfied. [Width decision](metrics/books_width.csv), [answer scores](metrics/books_scores.csv) and [new instructions](metrics/books_requests.csv) give the denominators and decisions. The conversations in practice include authored templates. The 320 new instructions test changed formulations and tasks. The separate 320 WITNESS cases combine names, role reversal, ordering and quantity changes. Their answers never enter the training input. [Role tests](metrics/books_witness.csv) and [spelling](metrics/books_spelling.csv) expose difficulties hidden by the averages.

On the small reading model the 6,144 PIN connections helped with known single names. PIN gave 53 / 56 / 50 of 64, and 7 / 6 / 6 on unfamiliar names. At 18M that was 54 / 61 / 59 and 6 / 1 / 0. No paired roles correct across PIN, its write-disabled comparison MUTE and LEARN on that test. The unseen names were also longer in word pieces. Only a matched comparison can isolate the cause.

For LEAF the simulator presented the notebook for the model. SWITCH full-text visits on original and swapped documents scored 62 / 63 / 64 of 64 per seed and the colour task scored 62 / 63 / 63. PRACTISE completed all 64 on both tasks across all three seeds. Erasing the image removed success. All use the same 64 histories. Page reading, spelling and task switching through marked pixels worked in this narrow setting. A zero score on an erased document does not demonstrate an appropriate response to a missing document.

## What changed and what might refute it

* SWITCH and PRACTISE mix task changes into the same writing practice stream. PRACTISE increases their share. If the model only repeats a recent answer it should fail an exchange of pages or a switch back to chat.
* PLEDGE lets a user current persist across the model's own reply. ECHOCHARGE lets self-generated currents write too. Compare these to each other and to PRACTISE for cancellation, interruption, novel requests, spelling and free responses. The physiological interpretation is speculative.
* CHRONICLE changes the joint reading and response course for both the ordinary electrical cascade (CHAPTER) and PLEDGE (ANCHOR). Practice includes longer public book excerpts and two authored long answer bases with variations. Check the first unselected response, completion, entities, coherence and copying. A long sampled continuation is insufficient. The first-draw and novelty rules are frozen in [the log](LEDGER.md).
* AFFIX adds fixed spelling contacts to PIN. MISFOLD rotates their correspondence. If a gain survives the rotation there is no basis to credit spelling alignment.
* PAD adds three light measurements to the text cascade at the beginning of a response and after a navigation key. The lamps encode highlight and open status from pixels. Control choices are learned contacts for Tab, Enter and Esc. No control contact inserts an answer. The device verifies the echoed character before advancing. Erased and exchanged lamps, a dropped first Tab, dry lexical choices and single-visit simulation are [reported separately](metrics/pad_results.csv).
* BOOKMARK practises reading the 16 visible glyph cells on entry, including the old text of the wrong surface. The visible font patterns are fixed templates inside the transition. A glyph strip can charge the same lexical electrodes as the question in a different phase. Physical echo parity comes from the image at entry. This is a change to the sensory interface. The attached control gets both changes with the old PAD parameters. The untouched control retains PAD's old parity convention. An empty strip gives no additional symbols. During training, packed lamp codes and glyphs represent the applied action's already visible effect. All those glyphs are excluded from response targets.
* BOOKMARK keeps the two actual surfaces, device levels and numerical state alive for three turns. It scores the initial write and unrelated interruption, then branches to original, exchanged, empty and visually covered documents. Each branch shares the prefix, so its visits are paired observations. On covered notes the parity light remains and new key echoes remain visible. A correct answer without an actual round trip fails. All events, timeouts, counts, interruptions and ten-step tensor-only restart comparisons stay in the private result. [Reconstructed visits](metrics/bookmark_results.csv) include failed prefixes and all 160-tick timeouts. A tensor restart is weaker than an independent OS restart.

## Reproduction

Start from the private roots and pinned data in [BOOKS.md](BOOKS.md). Use a fresh directory for every output. All below run from this directory. The training programs have no desktop access. The host uses a simulated body and veto only. Do not point these scripts at personal content.

```powershell
$d = Join-Path $HOME 'Documents/data/hybrid-circuit-v2/v2books/edition1'
$packets = Split-Path -Parent $d
python -I -B -u book_switch.py
python -I -B -u book_pad_data.py
python -I -B -u book_bookmark.py
python -I -B -u book_chronicle.py discussion library changes
python -I -B -u book_witness.py --alphabet "$d/alphabet.json" --out "$packets/witness.json"
python -I -B -u book_spell.py
```

For the following commands, set `$w` to the private training root that holds the matched reading parents, `$tag` to base or wide, `$size` to small or medium respectively, `$i` to 1, 2 or 3, and `$name` to the run prefix from the table. The `$flags` array contains the space-separated options in its row. All use `--kind rail` except where specified. Use the same device family for proof and continuation. Run on verified private arrays only.

| Run prefix | Kind | Parent | Steps | Options |
|---|---|---|---|---|
| pin, mute | matching prefix | prose | 2000 | `--brief --course --peak 0.00045` |
| switch | rail | prose | 2000 | `--brief --answers --switch --peak 0.00045` |
| practise | rail | prose | 2000 | `--brief --answers --switch --practise --peak 0.00045` |
| pledge, echocharge | matching prefix | prose | 2000 | `--brief --answers --switch --practise --peak 0.00045 --save 2000` |
| affix, misfold | matching prefix | prose | 2000 | `--brief --course --peak 0.00045 --save 2000` |
| chapter, anchor | rail, pledge | prose | 12000 | `--chronicle --parts 3,3,3 --brief --answers --peak 0.00036 --target 12000 --save 6000 --interval 1000 --stop 3` |
| pad | pad | prose | 2000 | `--brief --answers --pad --peak 0.00045` |
| bookmark | pad | pad | 4000 | `--brief --answers --pad --bookmark --peak 0.00026 --target 4000 --save 4000 --interval 1000 --stop 3` |

Example using the wide control surface followed by offline exams. These commands use a local CUDA training environment with the training dependencies in BOOKS. Remote workers used equivalent arguments with relative paths and numeric question packets. Do not duplicate a completed run. If a first proof is already verified, use the continuation line directly with its exact paths and configuration.

```powershell
$i = 1
$size = 'medium'
$tag = 'wide'
$name = 'pad'
$kind = 'pad'
$steps = 2000
$flags = '--brief --answers --pad --peak 0.00045'.Split(' ')
$run = "$name$tag$i"
$parent = "$w/prose$tag$i/parameters.f32"
$origin = (Get-FileHash -LiteralPath $parent -Algorithm SHA256).Hash.ToLowerInvariant()
$args0 = @('--device','cuda','--data',$d,'--size',$size,'--seed',$i,'--kind',$kind,'--origin',$origin,'--initial',$parent) + $flags
$proof = "$w/${name}pre$tag"
python -I -B -u book_train.py @args0 --out $proof --through 110
python -I -B -u book_train.py @args0 --out "$w/$run" --through $steps --resume "$proof/u000100.pt" --proof "$proof/proof.json"
python -I -B -u book_exam.py run --cases "$packets/questions.json" --run "$w/$run" --out "$w/${run}_exam.json"
python -I -B -u book_duty.py run --cases "$packets/duty.json" --run "$w/$run" --out "$w/duty_$run.json"
python -I -B -u book_request.py run --cases "$packets/request.json" --run "$w/$run" --out "$w/request_$run.json"
python -I -B -u book_request.py run --cases "$packets/witness.json" --run "$w/$run" --out "$w/witness_$run.json"
python -I -B -u book_request.py run --cases "$packets/spell.json" --run "$w/$run" --out "$w/spell_$run.json"
```

For seeds 2 and 3 omit the first line that trains 110 steps, and omit `--resume` and `--proof` from the continuation. For BOOKMARK substitute the same seed's PAD final for the parent. The last two comparison commands are only for registered fits. The [role reader](witness_scores.py) and [spelling reader](spell_scores.py) list the accepted run names. Offline page tests expect local source manifests and hash-verified flat weights, never downloaded executable checkpoints. The launcher trial compares all four display conditions by default. Replace `trained` with `old` and `attached` for the BOOKMARK controls. Use 4 pairs and `pilot` in place of `full` for the initial checks.

```powershell
python -I -B -u leaf_trial.py --seed 1 --lex practise --n 64 --name v2leafpractisefull1
python -I -B -u pad_trial.py --width wide --seed 1 --pairs 32 --name v2padwidefull1
python -I -B -u bookmark_trial.py --width wide --seed 1 --pairs 32 --variant trained --name v2bookmarkwidetrainedfull1
python -I -B -u pad_scores.py
python -I -B -u bookmark_scores.py
python -I -B -u report.py
```

Check [costs](COSTS.md) and [the experiment ledger](LEDGER.md) for actual status, predictions, commitments, exposures and failed runs. A recipe in the table does not imply that the run has completed or passed.

## Reasoning and retention

See [paired experiments](REASONING.md) for the long reading course, conditional width comparison, workbook and controls. BACKPAGE retests the old choice of field after learning to open a previous note.
