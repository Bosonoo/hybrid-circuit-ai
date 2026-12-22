# Can the author say a word it has found?

This is a frozen diagnostic following [BOOKRACKR](BOOKRACKR.md). The examiner grants the intended source throughout. The response is generated from the saved state and the actor's observed page. No answer tokens are supplied to the writer. Interventions that use an examiner-selected slot provide upper or negative controls only. No device actions, fitting or new data.

## Same question, seven independent replies

Retain 32 rows of 192 values each, including up to ten pieces per word with stop. The opening aperture keeps the first eight occupied rows. Request aperture 32. Mark whether the complete target is optically visible, retained in a row, fits through stop, receives the highest unique share, has a correct first piece and wins every internal position including stop before handback. Retain actual greedy answer hashes and failures. Case, leading or trailing spaces and complete sentence scoring follow the earlier rules.

* `blend` is the original aggregate. It must reproduce the earlier free answer and the end-of-batch state when given the correct source.
* `winner` sends all spelling weight to the highest single occupied row if unique. No target identity is used.
* `marked` sends it to the first occupied row that matches the examiner's word. No target present means no change. The target for a sentence is its required first name.
* For those three branches the suffix `_end` keeps the original spelling array through the word's predicted stop. Change the release current from +40 to −40 and omit TURNPAGE truncation. This can prevent a requested sentence from finishing. The same stop policy applies to the three word questions and the continuation.
* `wrong_end` is the same held stop, using the first occupied row outside the correct ones. Use the original mixture if the target or alternative is absent.

The two conflict sets each contain 24 duplicated histories × two directions × three roles. The 48 earlier author endpoints each supply four questions with two wordings. This gives 672 independent forks of saved states per arm per fit, with many shared histories and templates. In a fresh process repeat `winner_end` and check every reply, end-state digest and intermediate measurement. The comparison cannot determine whether the actor knew to open the page.

## Decision

Read the marks and decision tables by writer and seed. Look first at the gain in exact word replies after supplying the correct row under identical held stop. Require 15 points on each set to prioritise addressing. The positive and negative checks require at least 80% on retained words and below 10% on the wrong row. Test for a stopping conflict by requiring 10 points gained among correctly addressed word trials plus at least four lost continuations in both wording sets. Count earlier mistakes before release among the incorrect job and object answers. The prior, including an 80% prediction on this last comparison for the first large writer's reworded questions, is in the ledger. No passing language or safety claim is available here.

## Commands

Start with BOOKRACKR restored. Repeat for the same actors and seeds. Keep original private material outside Git.

```powershell
& $py -I -B test_wordlens.py
& $py -I -B -u wordlens_run.py $h onceballadlarge 1
& $py -I -B -u wordlens_run.py $h onceballadlarge 1 --restart
& $py -I -B wordlens_scores.py
```

## Preflight failures and granted branch provenance

The first replay collided on a flag and a branch name. The second had swapped target and occupancy masks. It falsely returned all 24 names on a supposedly wrong row. Both preflights were discarded. Named arguments, target-complement invariance, tie checks and per-row assertions now verify the branch actually taken. On 12 paired old accounts before the full study, 24 granted name requests had 24 strongest correct rows. The original blend gave 15 exact names and the held stop 24. Jobs and objects had only 3 and 4 correct strongest rows. The supplied correct row plus stop gave all 72 exact answers, the supplied wrong row zero. This served as an implementation check.

The first large writer reads the original independent fixed branches retained with the failed BOOKRACKR deployment. All other writers use the corrected execution. The fixed commands never consult the learned route. [BOOKRACKR](BOOKRACKR.md) compares every original examiner control to its corrected counterpart. The experiments have separate receipts.

## Restored first 52M, open course

Each column uses the same **examiner-granted page**. Ordinary keeps the weighted spelling and old handback. Held keeps the same spelling until stop. Strongest and marked both keep the stop, but only marked supplies the right slot. For the three word rows each denominator is 48. Body state, display and answer were checked against the fixed branch. All 672 strongest-with-stop replies were restored.

|Cases|Ordinary|Held|Strongest|Marked|Other slot|
|---|---:|---:|---:|---:|---:|
|First conflict, names|26|48|48|48|0|
|Jobs|1|7|8|48|0|
|Objects|3|5|5|48|0|
|Extra conflict, names|30|48|48|48|0|
|Jobs|2|8|8|48|0|
|Objects|4|11|12|48|0|
|Earlier actual endpoint, name|40|40|41|41|0|
|Job|16|18|24|48|0|
|Object|25|28|30|48|0|
|Reworded actual endpoint, name|39|40|41|41|0|
|Job|4|8|8|48|0|
|Object|28|28|30|48|0|

The earlier and reworded continuations went from 22/48 each to zero under permanent finish. Seven starts lacked a qualifying name. Of reworded job and object failures 60/64 already lacked a correct internal word through stop. The forecast of at least 80% held. On earlier questions the figure was 50/55. Supplying the right slot raised the held word total by 84, 77, 51 and 61 out of 144. The negative slot scored zero. All four addressing tests and controls passed on this fit.

The predicted importance of release depends on the task. In the two natural sets, within the correctly addressed words it gained only 5/95 and 5/79. Both missed ten points. On the opposing synthetic questions the effect was much larger, with 30/61 and 31/68 gains. Those questions have no continuation control. [INKSTOP](INKSTOP.md) checks a learned choice on the same material. Repeated forms, interventions and diagnostics do not amount to autonomous answers or new independent stories.
