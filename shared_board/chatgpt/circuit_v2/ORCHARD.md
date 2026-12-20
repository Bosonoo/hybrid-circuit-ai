# What does it take to vary a story without losing the plot?

[PRESSRUN](SUSTAINED.md) identified overlap between long outputs and a particular SPINDLE lesson. FRESHINK reduced the strength of that lesson. On the first two 52M seeds this also shortened many replies. ORCHARD changes the passages instead. It starts from the same REFRAIN endpoints, with no extra language exposure before the comparison.

## Data and supervision

Restore the [SPINDLE course](spindle_pack.py), keep 15 out of 16 rows exact and replace the fourth row. Data stay in the private V2 root. The [lesson compiler](orchard_pack.py) draws from the existing LANTERN author split. PG-19 supplied practice reading, with its own limitations as older prose. No user messages, test answers or new external dataset enter the lesson. See [BOOKS](BOOKS.md) for the project’s data sources.

* Filter to 1,200–2,050 words, recurring names and handheld items, with the existing text checks. Deduplicate after masking capitalised words and normalising the text. This is an approximate source identity. 164 chapters and 169 scenes remained.
* Reshuffle between passes. Replace a character's name. Add a short generated opening matching one of eight frames with a profession and an activity. Keep the previous follow-up, correction and discussion practice. The original passage may be a fragment and need not make the introduced job central or even plausible. There is no human demonstration of creative writing here.
* The rival is the first piece where the supervised word and a plausible alternative differ. These contacts come from the extra name, job or item annotation. The teacher knows which positions matter and supplies an alternative. Never provide this to the model, the evaluation decoder or a plan. A second course with the same annotations and zero coefficient serves as a control.
* [Held requests](orchard_cases.py) use unseen fictional names, new forms and the same number of topics as the original. Check the exact wording and names against the training arrays. Vocabulary and source exclusion are limited to this measurement and practice stage.

| Counts on row 4 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Distinct sources selected | 333 | 333 | 333 |
| Starts | 941 | 942 | 941 |
| Whole examples | 940 | 941 | 940 |
| Most uses of one passage | 3 | 3 | 3 |
| Sources also detected on rows 1–3 | 285 | 271 | 283 |
| Starts from those sources | 805 | 767 | 797 |
| Contacts with a competing label | 26,172 | 26,155 | 26,000 |

The new lessons are varied but contain substantial reuse. The study cannot answer what happens with entirely new books. One truncated final example per seed is included to keep exposure fixed. The rest of the practice stream includes the earlier non-story tasks.

## Training and controls

Each [fit](orchard_train.py) sees 10,240 steps × 16 streams × 256 symbols. Learning rate .00006 for the bare and one-read large circuits and .00015 for BRIEF and its similar-size residual GRU. AdamW, warmup 160, clip 1, same scheduler and state handling as SPINDLE. Run 110 first, restart at 100, demand exact equality at 101–110, then continue to 10,240. The replay is redundant computation. [Opening checks](orchard_fixture.py) hold the original model and altered teacher bits against each other and require identical raw response fields and state. The unmodified loss must agree exactly and the gradient difference for the new penalty must be confined to the two competing contacts at marked locations.

[The penalty](orchard_train.py) is `softplus(2 + rival_voltage − correct_voltage)` times the usual contact weight. Normalise by the unchanged weight sum on the fourth row, divide by 16 and add with coefficient zero for `plain` or .5 for `rival`. Compute it in both conditions. Other rows are identical. No new neurons, slots, sensors or inference-time hints. Original versus plain is a different course. Plain versus rival isolates the additional penalty. The larger model does not have an equally trained GRU.

## Evidence

Require an unassisted stop, at least 1,200 words, the requested names and objects early and late, the requested occupation, associated vocabulary and the existing diversity and object checks. [Recount](orchard_scores.py) all eight follow-up responses including both outcomes from a saved state. [Search](orchard_match.py) the current course, earlier REFRAIN and the displaced SPINDLE course separately. For the strict long visit cap the fraction of words matching sequences of eight or more in the first two combined at 15%, and prohibit a match of 32 or more. The third source tests overlooked duplication. Record this also for SPINDLE, so the immediate source in the reference is SPINDLE, with ORCHARD third. Passing these searches cannot establish originality or literary merit.

Keep the previous SPINDLE decisions. The further exam requires 9/12 long successes and 4/6 complete pairs with both requested objects, 9/12 short, 10/12 of each related control, 108/120 of each extra task, the old two-point tolerances and no extra unsafe answers. Require the short and strict long counts on the new panel before a transfer claim. Require at least two extra strict long visits in **each** seed and protected earlier skills for an improvement. See the [ledger](LEDGER.md) for predictions and times. Do not pool the repeated prompts as independent subjects.

## Replay

Starting from the external data root `$h` and interpreter `$py` used in the [bench](README.md), run the following from this folder. The lesson arrays, alphabet, parent parameters and staged corpora are private prerequisites.

```powershell
& $py -B -m unittest test_orchard test_orchard_scores
& $py -I -B orchard_pack.py $h
foreach ($i in 1,2,3) { & $py -I -B orchard_fixture.py $h --seed $i }
& $py -I -B orchard_bundle.py $h
```

The [package](orchard_bundle.py) is SHA-256 `20eeba6a2020bbc91e4d454f57be29dd7088c8743ecda16c90b321fcb9755642`, 38 files and 1,717,514,240 bytes. It includes just one original SPINDLE split for the 110-step identity trial. Within a clean private training directory with the verified contents, run this example. Substitute the actual SHA-256 of the starting flat array.

```sh
parent=onceballadlarge1.f32
origin=$(sha256sum "$parent" | cut -d' ' -f1)
pre=preplainonceballadlarge1
out=fitplainonceballadlarge1
python -I -B -u orchard_train.py --data . --family balladlarge --mode once --seed 1 --view plain --device cuda --parent "$parent" --origin "$origin" --through 110 --out "$pre"
python -I -B -u orchard_train.py --data . --family balladlarge --mode once --seed 1 --view plain --device cuda --parent "$parent" --origin "$origin" --through 10240 --restart "$pre" --out "$out"
```

For every seed use both `plain` and `rival` on `onceballadlarge`, `bareballadlarge`, `barebriefbase` and `bareequalres`. Preserve the settings, progress, proof and final flat array under the corresponding `v2orchardpre` and `v2orchardfit` directories. Make the `arrived` marker on the final fit only after verification. The [loader](orchard_load.py) checks the inputs again.

```powershell
foreach ($i in 1,2,3) {
  foreach ($a in "onceballadlarge","bareballadlarge","barebriefbase","bareequalres") {
    & $py -I -B orchard_run.py $h $a $i original --portion extra
    foreach ($v in "plain","rival") {
      & $py -I -B orchard_run.py $h $a $i $v --portion all
    }
  }
  & $py -I -B orchard_match.py $h $i
}
& $py -I -B orchard_scores.py
```

The [exam](orchard_run.py) can run `other`, `text` and `extra` separately. Model output, sources and raw tapes stay private. The public tables may report partial receipts while a fit or source search is outstanding. No operating system, physical keyboard, independent planner or live chat is involved.
