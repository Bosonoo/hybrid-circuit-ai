# Should an early word suppress its rivals?

[Original study](NEARLINE.md) · [Ledger](LEDGER.md) · [Cases](nearliner_cases.py) · [Circuit](nearliner_cell.py) · [Training](nearliner_run.py) · [Older manuscripts](nearliner_draft.py) · [Unit tests](test_nearliner.py) · [Recount](nearliner_scores.py)

Preserve all parent weights, examples, labels, updates and gate thresholds. Only the competition on a single displayed region changes. For local score s at word i, let p be its sigmoid. The word receives p times the unclaimed fraction after all earlier words. This is the product of their (1 − p) values. Normalise once over occupied sites, with zero for an empty page. The reverse test passes the remainder in the opposite direction. Earlier empty sites have no effect. This is a direction imposed by the design. Shapes, lexical values, observed word boundaries and the exact target alphabet follow the original. The forward relay, reversed, ordinary softmax and shuffled arms each train 32 weights. The typography-only relay trains 16.

Recomputed the earlier softmax result exactly including every earlier attention fingerprint. All six arms of the forward study have independent process replays. Each fresh panel contains 96 pairs at each of seven offsets. All names differ from practice and the prior development cases. The first eight words may come before the name. A different later capitalised name remains inside the field. Test letters must agree through stop.

|Reader|Plain|Forward|Reverse|Weakest forward pairs out of 96|Worst earlier loss out of 256|
|---|---:|---:|---:|---:|---:|
|Circuit 1|1077|1074|1102|54|8|
|Circuit 2|1087|1113|1122|51|30|
|Circuit 3|1064|1073|1096|63|2|
|GRU 1|1066|1083|1092|51|2|
|GRU 2|1131|1154|1158|56|34|
|GRU 3|1119|1135|1145|61|2|

Each total is out of 1,344. Forward never achieved 90%, the minimum 80% pairs at every offset or the five-point advantage over both alternatives. Both directions failed to qualify. The hypothesised benefit of giving earlier words first claim did not hold. A failure of this specific gate cannot rule out other forms of feedback.

On a separate prefix stress test, initial lower case gave forward reads of 181/180/183 out of 192 for the circuit and 184/173/181 for the GRU. The same heading words in title case yielded 49/92/48 and 76/61/46. These tests share the names, the subsequent text, punctuation and the writer. Only the capital letters change. A misplaced place name scored 147/148/123 and 139/147/127. Omitting the comma after a name with a conventionally capitalised prefix gave 72/105/68 and 68/53/104. These last two conditions change more than one aspect relative to the lower-case test.

The first large writer had three qualifying openings across four manuscripts. Plain read all three. Forward and reverse read two. Typography and the first-position shortcut read all three. These are optical controls, with no evidence of purposeful checking or typed replies. Keep the earlier display choice frozen.

## Reproduction

Use the same CPU environment as NEARLINE with the preinstalled tokenizer on the import path. The following are the Python entries. Pass the private data root as `$h` and substitute each available family and seed when checking real openings.

```powershell
& $py -I -B -u test_nearliner.py
foreach ($seed in 1,2,3) {
    foreach ($phase in 'fit','repeat') {
        foreach ($actor in 'rich','grurich') {
            & $cpuOnly -I -B -u nearliner_run.py $h $seed $actor $phase
            if ($LASTEXITCODE) { throw 'nearliner' }
        }
    }
}
foreach ($phase in 'test','repeat') {
    & $cpuOnly -I -B -u nearliner_draft.py $h onceballadlarge 1 $phase
}
& $py -I -B -u nearliner_scores.py
```

[Complete scores](metrics/nearliner_summary_01.csv) · [Paired masks](metrics/nearliner_cases_01.csv) · [Older openings](metrics/nearliner_drafts_01.csv). Follow subsequent numbered shards for remaining rows. Zero paid spend.
