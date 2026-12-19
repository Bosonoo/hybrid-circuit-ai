# Does a learned connection keep the right person in the right role?

In a short written lesson one person gives something to another. A third person keeps a second object. Reverse the two people without changing the question. Each pair earns one point only if **all six answers** are spelled exactly, including the two unchanged answers. Names never seen in practice, unfamiliar uses of objects and unfamiliar ways of expressing a transfer are three different tests. See [the generator](parcel_world.py), [results per seed](metrics/parcel_fits.csv), [controls](metrics/parcel_controls.csv) and [registers](LEDGER.md).

## Exposure and limits

A lesson event has at most 14 words or punctuation marks and ten letters per word. Spaces and punctuation are split by rule. The model gets one boundary per event. A learned local listener mixes the first three letters from every word into two possible values and forms two context vectors. There is no name list, correct address, role, read or write signal at runtime. The spelling path knows that each answer is three lowercase letters. Supervision is the three final characters. Six percent of practice is simple repeat practice. Events per lesson rise from one to three to six before the question. The long test uses twelve. A new teaching example begins with fresh state. History continues through the example.

Every event uses four internal updates. The bank has 64 rows and 96 values per row. Two address vectors and two gains write together. A third address reads. Product addresses have two learned factors of length eight. Flat addresses predict all 64 contacts together. An ordinary replacement uses bounded incoming mass. A delta update adds the two outer products of key with gated prediction error against the same pre-update bank. At clock one, early writers can read an altered bank on later clocks. At clock four the last read precedes the write. [Transition](parcel_cell.py) and [treatment effects](metrics/parcel_effects.csv).

All ten forms got 2,400 Adam updates in batches of 64 at .0025 with global clipping at 1. The seeds are 1, 2 and 3. Each seed reuses practice across forms. The eight circuit treatments cross address, update rule and timing. GP4 retains the same product memory and four-step late update with a GRU cell. The ordinary GRU has a comparable number of trainable coefficients but only 73 mutable currents, no 6,144-value bank and its own learned output layer. It cannot isolate the value of RC dynamics. The forms with a bank all got 512/512 core pairs and 128/128 long pairs per seed. The ordinary GRU got 0/512 and 0/128, despite spelling all 256 isolated repeats. The predictions that product keys, late writes or delta writes would be individually necessary for the core tasks failed. There is no winner on that saturated test.

## Move the objects into different roles

The first six of eight objects could be transferred in practice. The last six could be kept. In the combination test the last two must be transferred and the first two kept. We changed the address construction **once**. [PARCELR](parcel_route.py) learns one shared mixture of the words, generates one eight-contact factor from that mixture, and attenuates the selected words before forming the other factor from context and live state. The mixture receives no object labels. This adds 296 trainable coefficients. PD4 goes from 109,826 to 110,122. [All fitted arms](metrics/route_fits.csv) include unchanged controls with initialisation and streams crossed, alongside the new construction.

| Held condition out of 128 pairs | PD4 original | PD4 revised | GP4 original | GP4 revised |
|---|---|---|---|---|
| Earlier combinations | 4 / 127 / 39 | 128 / 128 / 128 | 79 / 128 / 13 | 60 / 128 / 128 |
| Fresh combinations | 5 / 128 / 35 | 126 / 128 / 128 | 88 / 127 / 10 | 56 / 128 / 128 |
| Fresh long histories | 128 / 128 / 128 | 127 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Fresh ways to say the transfer | 56 / 58 / 65 | 67 / 71 / 70 | 63 / 37 / 58 | 71 / 9 / 66 |

The revised circuit gained 214 of 384 combination pairs on each deck, 55.73 percentage points. Its new words test is still close to half. The unchanged circuit with each initialisation against streams 1, 2 and 3 got 4/69/42, 113/127/115 and 101/121/39 on the earlier combinations. Initialisation and the examples both matter. [Breakdown](metrics/route_panels.csv) and [gains](metrics/route_gains.csv).

## What did the two factors actually do?

[COILTEST](coil_run.py) uses 128 fresh lessons with six people and two objects. Each hybrid query borrows only one of two final address factors from a different question. There are 1,536 tests per direction per fit. A correct crossed answer should retain one question's role while changing its object, or vice versa. A whole query swap and intact queries are controls.

The original PD4 gave 381, 325, 470 intended answers on the first swap. GP4 gave 304, 166, 309. The revision produced 429, 1,536, 1,536 for PD4 and 1,536 for GP4 on each seed. Revised PD4 seed 1 therefore failed the all-seed interpretation even though it answered ordinary questions. [Both directions](metrics/coil_hybrids.csv), [key similarity](metrics/coil_overlap.csv) and [decisions](metrics/coil_decisions.csv). An early check used 32 in place of the 26 output letters on the last axis. It stopped before scoring and was corrected.

All twelve fits kept all six answers correct for every correction, denial and hypothetical case. No fit preserved its matrix bit for bit on the two no-change cases. For revised PD4 the mean relative changes on denials were .02636, .00592 and .02822. On pretend changes they were .03806, .01688 and .01695. Real corrections moved the matrix by .7076, .7357 and .6899. Correct answers after one interruption do not establish safe long-term storage. [Measurements](metrics/coil_changes.csv).

## Reproduction

From this directory use a private empty output root `$h` outside Git and the local PyTorch interpreter `$py`. Early checks use separate names. Default training expects CUDA. The CPU fallback changes the numerical environment. Record its results separately. The reporting programs read the private data root in [report.py](report.py). The visual task uses [separate trained projections and manual interface conventions](VISUAL_DESK.md).

```powershell
& $py -I -B -u parcel_world.py $h
& $py -I -B -u parcel_train.py $h PD4 GP4 GRU --seeds 1 --pilot
& $py -I -B -u parcel_train.py $h PD4 GP4 GRU FR1 PR1 FD1 PD1 FR4 PR4 FD4 --seeds 1 2 3
& $py -I -B -u parcel_eval.py $h --wait 7200
& $py -I -B -u parcel_scores.py
& $py -I -B -u route_run.py $h train
& $py -I -B -u route_run.py $h score --wait 5400
& $py -I -B -u route_scores.py
& $py -I -B -u coil_run.py $h
& $py -I -B -u coil_scores.py
& $py -B -m unittest test_parcel test_route
```

## A thousand interruptions

[STAY](stay_run.py) tests the trained models with unmodified gain or a fixed .5 threshold at every write. The first PD4 seed retained all six answers after 1,024 denials on 63/128 histories, after pretend statements on 86, and after a mix with ordinary questions on zero. With the threshold it got 112, 128 and 30. GP4 seed 1 got 128, 128 and zero both ways. Numerical preservation is much harder. Even the threshold left the first PD4 completely unchanged on only 70, 100 and 25 histories. [Per-length rows](metrics/stay_rows.csv) and [gates](metrics/stay_gates.csv). The correction probe always starts at the measured state and leaves the main history untouched.

DIODE trains a separate scalar *within the transition* using existing word currents. In training only, [a forced contact and no contact](diode_train.py) generate two futures of the same state. A sum of nine correct subsequent letter log probabilities determines which one receives a higher score. This is compared with an explicit practice label, shuffled outcomes and no protection. The scalar is positive or closed on the original model's proposed write, while the recurrent cells remain live. Effects on correct changes, old skills and unfamiliar language are needed before credit. All four tasks here use sentence contacts and fixed formatting. The public scripts generate the data from their seed.

```powershell
& $py -I -B -u stay_run.py $h
& $py -I -B -u stay_scores.py
& $py -I -B -u diode_train.py $h
& $py -I -B -u diode_eval.py $h --forms PD4 --wait 3600
& $py -I -B -u diode_eval.py $h --forms GP4 --wait 3600
& $py -B -m unittest test_stay
```

## When the facts survive but a correction fails

[All four DIODE arms](metrics/diode_gates.csv) were tested with the same 128 held histories in each wording condition and identical scored checkpoints. In the table, a pair gives the number with six correct answers **before and after** a genuine correction at the end of 1,024 interruptions. It is two counts on the same test. A row covers three separately fitted models. Six questions are alternate readings of one state, each measured in isolation.

| Future-trained permission | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Circuit, familiar wording | 126 → 67 | 128 → 88 | 128 → 102 |
| Circuit, rearranged wording | 121 → 21 | 128 → 44 | 128 → 120 |
| GRU with the same memory, familiar | 128 → 66 | 127 → 106 | 128 → 85 |
| GRU with the same memory, rearranged | 128 → 2 | 58 → 49 | 111 → 53 |

Each architecture lost the complete set on every unprotected and shuffled history. The future test offered a large benefit. It sometimes let the wrong messages change the matrix anyway. In the six circuit panels the future permission kept the matrix unchanged through every interruption in 623/768 tests, compared with 764 with direct labels. Correct answers after the requested change were 442 and 443, respectively. The corresponding GRU numbers were 286 vs 768 and 361 vs 376. The 768 observations repeat the same 128 underlying histories. [All lengths and controls](metrics/diode_lengths.csv). None of the 48 panels met the combined requirement. The extra signal sees individual letters in word groups. It trains on held and opened contacts by simulation in practice. It sees no future question or teacher decision when tested.

[JUNCTION](junction_run.py) reused each of six parents and applied the same change under ten different beginnings. With the three original forms the circuits got all 384 tests per seed. With the three rearranged ones this dropped to 64, 101 and 362. Replacing only the internal context with its counterpart from the unadorned statement added 26.82 percentage points. Replacing just the object added 0.17. For the GRU replacing context gained 34.46. This is a diagnostic requiring privileged knowledge of which words to omit. [Individual cases by condition](metrics/junction_rows.csv) and [effects](metrics/junction_effect.csv). The unadorned sentence itself sometimes failed.

[DIODER](dioder_train.py) asks what the previous state would have answered without seeing the message. If any letter of the three subsequent answers must change, an extra training loss teaches permission. The model also adjusts 6,464 existing word projection and selection parameters through the actual proposed write to make its later replies right. The signal uses the desired answers in training only. No explicit role or event labels enter either loss. If an earlier answer is already wrong, this rule can teach a mistaken update. [Practice decisions](metrics/dioder_evidence.csv), [changed and protected answers](metrics/dioder_gates.csv), [old skills](metrics/dioder_old.csv). Early example, circuit seed 1. Familiar and rearranged corrections rose to 125 and 100 of 128, the matrix stayed identical in all 128 before each correction, and ordinary old histories fell to 120 of 128. It misses the retention requirement.

Run from a clean private data directory with the earlier fits and controls. The second evaluation checks the exact branch output against the original, then changes the draw of histories. Each run rejects overwrites.

```powershell
& $py -I -B diode_scores.py
& $py -I -B junction_run.py $h
& $py -I -B junction_scores.py
& $py -I -B dioder_train.py $h --device cpu
foreach ($f in 'PD4','GP4') {
    & $py -I -B dioder_eval.py $h --forms $f --modes prior both newgate listener
}
& $py -I -B dioder_scores.py
& $py -B -m unittest test_diode test_dioder test_junction
```

### All six DIODER fits

The independent draw tested 128 histories per seed and condition. The table counts correct acceptance of a correction. The other requirements cover unchanged facts, earlier tasks and unauthorized writes.

| New wording | Original | Gate only | Listener only | Both |
|---|---|---|---|---|
| Circuit PD4 | 18 / 30 / 112 | 18 / 30 / 112 | 82 / 85 / 128 | 91 / 85 / 128 |
| GRU GP4 | 4 / 48 / 45 | 4 / 47 / 54 | 109 / 128 / 116 | 112 / 128 / 112 |

Adapting the listener helped most. Together the changes gave 304/384 for the circuit and 352/384 for the GRU, up from 160 and 97. On familiar corrections the corresponding scores were 378 and 384. The circuit's first seed lost eight old successes. In the new histories its three fits made 0, 1 and 5 unauthorized writes. The GRU proposed none on this check. Only GP4 seed 2 passed the entire new panel. This supports the predicted improvement and the expectation of a retention problem. It does not qualify any model family. The two separate exposure draws, other gate failures and the exact matrix comparisons are in [all 96 rows](metrics/dioder_gates.csv), [old skills](metrics/dioder_old.csv) and [controlled changes](metrics/dioder_effects.csv).
