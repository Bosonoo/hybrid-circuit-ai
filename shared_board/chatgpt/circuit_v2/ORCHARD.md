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

## Interrupted attempt

The first seed-one one-read plain run stopped with a nonzero exit and no diagnostic traceback. The available memory counters recorded no kill. Preserve uncertainty about the cause. It logged the initial state at 100, measurements through 320 and a verified restart. The remote supervisor then kept the trainer separate from its transport and checked an exit receipt. The same fit restarted from the original verified update 100 and reached 10,240. All seven events agreed after excluding intervals, throughput and elapsed time. The [seven original events](metrics/orchard_interrupted.csv) are a failed execution receipt, not another fit. See [verification](orchard_stop_scores.py). The comparison and working settings remain unchanged.

## What happens after the word OK?

The [added diagnostic](orchard_echo_scores.py) is descriptive. It follows inspection of two early outputs and leaves the tests unchanged. Among 12 new long requests for each of the three original one-read larger seeds, all 36 visits acknowledged both a real and an imagined change. Zero got the object right on both paths. On the older wording the same measurement is 10, 8 and 8 of 12. Both the cases and the wording changed. This comparison by itself cannot identify the cause.

On seed one after the changed course without a rival penalty, the corresponding figures on the original and added cases are 7 and 0. On the added set one draft repeated the requested name ten times consecutively. Six of six original pairs and two of six added pairs contained their respective objects and excluded their alternatives. Those facts cannot certify a coherent story. The [panel table](metrics/orchard_echo_panels.csv) counts different answers after the same saved state, adjacent name runs, common three-word runs and identical drafts within a pair. A recurring capitalised word away from sentence starts can belong to another character or be a common word. See the [separate logging decision](LEDGER.md). All this is after generation.

After all three source checks for a seed, use `& $py -I -B orchard_reader.py $h orchard_first --seeds 1` for that seed. With all source checks use `& $py -I -B orchard_reader.py $h orchard_comparison`. The [local reader](orchard_reader.py) validates private evidence and writes a self-contained [reading view](orchard_reader.html) under `private_readings` in the private data area. It never opens a live screen. The generated files contain model output and can contain phrases from its source texts. Keep them out of Git. On long tasks the reader requires the strict joint threshold on the two associated courses. Other controls use fresh states. The public template contains no answers.

### Second interrupted fit

On seed two, the large one-read rival trainer exited with status 139 after the last logged update at 768. The machine reported a segmentation fault. The underlying cause is unresolved. Preserve all 14 records with the status, including the exact restart proof and raw log digest. The fresh process started again from the same calibrated update 100 and reached 10,240 at 12:06 UTC on 20 December. All 14 earlier records matched when timing was stripped. These are repeats within a single training stream. They buy no extra vote. See [receipt and loss comparison](metrics/orchard_stops.csv) and [checks](orchard_restarts_scores.py).

`& $py -I -B orchard_restarts_scores.py`

## Outcome on all three seeds

All 24 new fits came back with verified final weights. The [comparison](metrics/orchard_decisions.csv) uses both large variants, the small circuit and a small GRU with each of three seeds. [Held stories](metrics/orchard_stories.csv) also have the earlier endpoints. The table below pools the two large variants over three seeds, twelve requests per fit in each set. The 72 observations per row reuse the twelve underlying prompts. They are neither independent authors nor distinct tasks.

|Course and test|Reached 1,200 words|Also stopped|Draft words|Eight-word coverage|First item|Correct on real change|Kept on suggestion|All follow-ups|
|---|---|---|---|---|---|---|---|---|
|Original, first|27|27|53,270|78.7%|54|72|55|20|
|New plain, first|24|20|60,528|2.9%|37|71|42|19|
|New rival, first|22|19|60,652|2.8%|40|72|40|16|
|Original, extra|27|26|56,533|72.3%|50|13|14|0|
|New plain, extra|19|12|52,162|1.0%|40|12|8|0|
|New rival, extra|22|18|58,305|0.8%|33|13|12|0|

Coverage is the share of all output words inside exact contiguous runs of at least eight words seen in the immediate training course. It is length-weighted. The table also gives the wider scans separately in the linked CSV. The comparison against all three courses on the first set is 78.8%, 3.0% and 2.9%. This leaves earlier sources and the possibility of paraphrase. Lower word overlap does not establish originality or coherence.

Every large fit beat the 30-point overlap prediction. I expected shorter drafts. Fewer first-set drafts reached 1,200 words, but the mean lengths climbed from 740 to 841 and 842, so that prediction was incomplete. Overlap stayed high on the short first set, 79.7%, 86.6% and 87.0%. [Comparing the extra loss directly](metrics/orchard_contrasts.csv), the large first-set item gains were +1, +3, −1 in the bare model and 0, 0, 0 with the extra read. It cleared the predicted two improvements across six fits and still fell short of the earlier family overall. The baseline had two complete pre-overlap long visits on the first set. Neither new large condition had one. No new small fit passed the joint task either. None of the twelve large extra-set fits missed a requested OK in either branch. None answered the entire follow-up sequence correctly. This is why [HINGE](HINGE.md) trains on the consequences after an acknowledgement.

The earlier [private reader](orchard_reader.py) has now been checked on all 1,728 displayed drafts and replies, 565,965 draft words. It marks 32 successes on short visits and zero on the strict long test, retaining both good and bad outputs. Use the local command above to review them. These texts are excluded from Git.
