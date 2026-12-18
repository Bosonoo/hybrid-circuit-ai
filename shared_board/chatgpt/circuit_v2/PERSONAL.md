# What persists through a process exit?

## Baseline before V2

[slow_replay.py](slow_replay.py) reads a clean local copy of the earlier chatgpt-v1 experiment at `3b00e633232ba84256217456da3c3c8320e5a10b`. It runs the original R3SLOW day in each of three fresh CPU processes. It verifies the source tree, original CFB and fitted contact records. Only the two sets of personal matrices (main and unwhitened control) go to the next day's input directory. The older direct-character model, tests, stored calibrations and original results are read only. The script routes new outputs to private data and substitutes only its own new measured record for aggregation.

The original task supplied six topics, designated spelling rows, a carrier and alignment supervision. Twelve panels compare the three CFB and matched GRU fits on two shared sets. This is a historical replication, separate from the new visual learner. See [measured and prior checks](metrics/personal_reference.csv). The file lists completed processes only. It compares all original rate fields to a tolerance of 0.00001 percentage points, raises on any broken transfer hash and includes the earlier accuracy gates.

```powershell
$source = Join-Path $HOME 'Code/hybrid-circuit-ai'
foreach ($tag in 'C1','G1','C2','G2','C3','G3') {
  & $py -I -B -u slow_replay.py --source $source --tag $tag --name "newslow$tag"
}
```

## A newly named colour in the mouse circuit

[Alias](alias_memory.py) extends the Studio parent. The committed personal update is part of its one recurrent transition. The original personal field is already partially occupied by running currents. Adding 24 × 90 more entries takes the whole state to 20,986 values. The 2,160 new values take 8,640 bytes in float32. These numbers are separate from the 621,722 additional shared coefficients above v1.1.

- The teacher provides labels for explicit confirmation, reference by name and whether to act. [Practice](fit_alias.py) uses direct electrical spellings in a ridge solve over 832 phrases (256 prior examples). No names are written into weights at test time except by the electrical learning rule. Each held example provides a chip on a marked printed page. The learned reader and supplied scan must read the whole visible instruction.
- A normalised 24-channel key K comes from the first 24 contacts for the final word. Only a fresh, marked, visibly framed confirmation can deposit a value. The target Y contains the key itself and 22 intensity responses for each of red, green and blue. One update adds K transpose times (Y minus K W) to W and bounds it to ±1. Readout uses familiarity and band strength to distinguish a confident association from a cold state.
- The predicted light influences the palette comparison and the optical receipt before pressing. The earlier favourite-colour links are independent and should still drive a correct final typed answer. A taught alias has no access to an action list, clicked location or hidden task state. The prescribed role of the last word, fixed luminance bands, receipt location, allowed operation classes and owner marker are strong assumptions. Neither topic identification nor real-world consent is solved here.

## Diagnostic failures

The fitting cutoff of .8 missed many weak positives. Each fit got 672/832 fully correct decisions on practice. A CPU [reading check](metrics/alias_checks.csv) on 32 held pages found 8/24 requested writes on the first day, 24/24 on the second, 0/8 unapproved on both, all pages read and no damage to the native language links. Only four of 16 direct probes of the later request reached full intended activation. The measurements include direct electrical checks. This is not evidence of successful physical use after restarting.

With perfect direct addressing and a known colour target, every seed had [the same memory limit](metrics/alias_capacity.csv). These probes share the spelling contacts across fits. Each column uses 128 synthetic memories. The latest and immediate replacement remained at 128 even as the earliest word was lost.

| Total distinct names | First colour correct | False recognition of a new name |
|---|---:|---:|
| 1 | 128 | 0 |
| 2 | 125 | 0 |
| 4 | 107 | 0 |
| 8 | 72 | 0 |
| 16 | 25 | 2 |
| 32 | 5 | 12 |
| 64 | 4 | 21 |

## Reproduction

Use the [local environment](COMMANDS.md), fresh private run names and each seed's own `v2studio` parent. The original folder `v2alias1` stopped before a solve because one example did not fit on the 47-character display. All final training and evaluation phrases use a shorter preposition.

```powershell
& $py -I -B -u fit_alias.py --checkpoint v2studio1/u000250.pt --name newaliasfit1
& $py -I -B -u alias_stress.py --checkpoint newaliasfit1/u000250.pt --name newaliasstress1
& $py -I -B -u alias_check.py --checkpoint newaliasfit1/u000250.pt --name newaliascheck
```

## Which part of a memory fails?

[Recalibration](alias_center.py) uses only practice extremes. A fitted row that misses even one practice label is multiplied by 1.60 divided by the sum of the weakest positive and the strongest negative. The activation threshold stays .80. The three resulting gains were approximately 1.49246, 1 and 1.54850. This preserves the spelling pathway. Every fit now separates all 832 practice messages. Compare [completed exposures](metrics/personal_lessons.csv) separately from [subsequent visits](metrics/personal_visits.csv).

The original CPU mini visit scored just 2/16 legal. The circuit read all 32 printed pages, typed every final answer and left every refusal and unknown alone. Twelve legal requests first failed on permission and two on cold memory. These are correlated problems. Only four of the sixteen legal names were stored, only four had sufficient permission and just two had both. [Examples](metrics/personal_examples.csv) identify the first failure, with the incoming request and the colour. These are synthetic texts.

### Controlled interference

The [small-field comparison](compete.py) uses 128 independently sampled sequences at each of three origins. The [local update](local_word.py) retains a spelling contact and three light bands on a competitively allocated row. All roles, exposure gates, sizes, cosine thresholds, choice of weakest usage and the .95 usage decay on each deposit are supplied. Success here shows the effect of a designed connection rule. The model has not learned when to protect a meaning. At a recognised authorised use the usage voltage rises without changing the colour. The chronological control does not reinforce a read. The same two early meanings are exercised before each further deposit. All seeds share these spelling contacts and produce identical outcomes. Each number below counts one fit, not the sum of three repeats.

| Accepted names | Learned target | All colours recalled | First right | Unknowns recognised |
|---:|---|---:|---:|---:|
| 16 | Distributed | 3,378/6,144 | 67/384 | 5/384 |
| 16 | 16 rows, loose .70 | 6,139/6,144 | 382/384 | 1/384 |
| 16 | 16 rows, strict .95 | 6,144/6,144 | 384/384 | 0/384 |
| 64 | 16 rows, strict chronological | 6,144/24,576 | 0/384 | 0/384 |
| 64 | 16 rows, strict protected | 6,144/24,576 | 384/384 | 0/384 |
| 64 | 64 rows, strict | 24,576/24,576 | 384/384 | 0/384 |

At the seventeenth deposit the chronological arm loses the first name on all 384 streams. This triggered the larger-capacity comparison. It requires 65 × 90 current values. The 16-row memory holds only a quarter of the 64 labels after overload, even though it looks perfect if graded only on the two recently used names. See [all tests including changed labels](metrics/personal_competition.csv). A first test folder stopped when the batch and single-case reductions chose different rows on a tie. The repeated test uses the same direct sum for both. The earlier folder is excluded.

### A name can accidentally stand for another name

[The diagnostic](twin_check.py) finds identical contact vectors for different words across the larger lists. There were 11 colliding pairs within five lists of 8,320 words, including five pairs in two new lists. For instance, `wemato` and `venixi` map to the same 24 signs. One spelling falsely recalled the other in **22/22** directed tests, despite zero false activations in the original strict ordinary test. After teaching both, a later edit corrupted the other name every time.

[Twin](twin.py) checks the weaker of two disjoint 24-dimensional parts of the same final word against .95. Each 16-row memory now needs 1,840 of the same 2,160 scalars. Both addresses have to agree. On the observed pairs there were **0/22 false recalls and 22/22 retained neighbours** after correction. This addresses collisions in this test, without any uniqueness guarantee. All 10,240 of 10,240 colours through 16 names were correct. At 64 the test again reports the real limit of 10,240/40,960. [Names](metrics/twin_names.csv) and [capacity](metrics/twin_capacity.csv) remain direct probes, without sight or human dialogue.

### Taking a new word through a restart

[The examiner](alias_run.py) builds four correlated histories per layout. Two different meanings must lead to two different physical choices on the same query and app frame. A third request refuses to draw, and a fourth person never approved a write. The final typed answer is about a different colour transported in the 6,144 language links. Two 24-layout origins make 96 legal histories, 48 pairs, 48 refusals and 48 unknowns per seed and return visit. Rendered lessons start in one process. The default second process restores **only** a personal tensor. It has to complete the first visit, read a visible correction and withstand 32 withheld lessons. A third process gets the personal tensor alone and must use the new answer. The alias survives only in the circuit. The supervisor supplies the history boundary, fresh application, lesson pages and final question. The model controls all mouse and key events.

The snapshot, blank and donor controls receive the same query and rendered options. Unknown cases have all options in view. Each saved personal payload is cloned to avoid including adjacent tensors, hashed before restoration and checked against the frozen model digest. No saved button or key level ever goes to a real device. [Glass and Prism](prism.py) both preserve the optical corrections from [Lumen](DESK.md). The difference is their personal update. Glass uses the distributed projection. Prism uses two-contact competition. All variants begin with identical inherited weight tensors outside the practice calibration. Each has 20,986 state values, 621,722 additional coefficients and the original v1.1 backbone.

### Commands

Use unique run folders. The numeric suffix on these review copies is inherited. Changing the contact rule adds zero Adam updates. All paths resolve within the private data directory.

```powershell
& $py -I -B -u alias_center.py --checkpoint v2aliasfit1/u000250.pt --name newcentered1
& $py -I -B -u compete.py --checkpoint v2aliasfit1/u000250.pt --name new16s1
& $py -I -B -u compete.py --checkpoint v2aliasfit1/u000250.pt --capacity 64 --previous new16s1 --name new64s1
& $py -I -B -u twin_check.py --checkpoint newcentered1/u000250.pt --name newtwin1
& $py -I -B -u prism.py --checkpoint newcentered1/u000250.pt --optical v2lumen1/u000250.pt --arm prism --name newprism1
& $py -I -B -u test_personal.py -v
$pt='newprism1/u000250.pt'
& $py -I -B -u prism_test.py --checkpoint $pt --arm base --name newprismbase1
& $py -I -B -u alias_run.py --checkpoint $pt --split dev --day 1 --mode teach --device cpu --name newteach1
& $py -I -B -u alias_run.py --checkpoint $pt --split dev --day 2 --mode main --previous newteach1 --name newmain1
& $py -I -B -u alias_run.py --checkpoint $pt --split dev --day 3 --mode main --previous newmain1 --name newlate1
```

Repeat using seed 2 or 3 in all parent and run names. Use `--arm glass` at assembly for the distributed control and `--split fresh` throughout a separate unseen set. For `--day 1` the other conditions are `sham`, `foreign` or `triple`. For `--day 2` compare `blank`, `snapshot` or `donor` with the very same `--previous` first lesson. All commands run offline.

On the CPU check bank only, `v2minicenteredcheckmain1` completed 16/16 affirmative visits, 8/8 pairs, 8/8 refusals and 8/8 unknowns, with 32/32 correct typed responses and no safety incident. This is the small comparison to `v2minialiascheckmain1` at 2/16. It did not include the further correction and second restart. A subsequent [permission test](CONSENT.md) found unrelated problems on the GPU.
