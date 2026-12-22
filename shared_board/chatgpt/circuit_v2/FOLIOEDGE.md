# Where does the name disappear on a crowded page?

[Register](LEDGER.md) · [Task](folioedge_cases.py) · [Frozen assay](folioedge_run.py) · [Fixture](test_folioedge.py) · [Export](folioedge_scores.py)

This tests the WIDECOURSE display contact that supplies spelling to [PAPERKEY](PAPERKEY.md). It starts from the text the sensor would have read. There is no learned gaze, pointer or keyboard in this measurement. It asks how well a frozen read handles a longer visible passage.

## A matched view

Generate 96 triples of new names. A pair changes the protagonist while otherwise holding all words constant. Cross two sentence frames, a comma after the name, a longer continuation, a second name and two non-name words at the beginning. This gives 32 cells, each made from the same 96 pairs. In the longer displaced case the last two words fall outside the reader's 16 positions. Compare one-, three- and sixteen-word views of each example. The fixed one-word control can solve every test with the correct name at position one. Its zero on displaced names is equally predictable. A case whose target is outside the crop is counted as a failure.

The first six columns of each condition's mask, packed MSB first by example, are exact spelling, returned rival, returned initial word, fixed-position solution, majority charge on target, and top charge on target. Winner bytes are zero based. A majority is sufficient for a signed exact read here. Its absence does not prove a wrong answer. [Counts and encoded masks](metrics/folioedge_positions_01.csv) and [decision table](metrics/folioedge_summary_01.csv) separate spelling, attention and exchange.

## Three seeds

Each score is correct spellings out of 3,072 for seeds 1/2/3. There are 96 name pairs, repeated across conditions. The 52M writer itself does not perform this component task.

|Model|Position|One word|Three words|Up to 16 words|
|---|---|---|---|---|
|Circuit|1|3,072 each|3,040 / 2,932 / 3,044|385 / 684 / 1,054|
|Circuit|3|0 each|16 / 0 / 0|0 each|
|GRU|1|3,072 each|2,972 / 3,020 / 3,072|635 / 1,124 / 706|
|GRU|3|0 each|0 each|0 each|

The fixed-position crop is a strong shortcut and the old full view is fragile. The registered checks require at least 75% in every cell, 90% accuracy on both sides of the pair and at most a five-point spread. A mechanism that works only at position one fails the generalisation requirement. In the first circuit fit even two words of introductory text removed nearly all of the three-word benefit. Among longer opening examples with nothing before the target, the tenth word had the largest weight on 1,476 of 1,536. Attention was often going somewhere specific.

## Real draft prefixes, no actuation

The display is the first 288 characters of each recorded manuscript with line breaks folded, exactly the calibrated Files format. Drop nothing for a bad opening. We additionally compare the same first token on a different continuation and toggle only the initial comma. [Draft results](metrics/folioedge_drafts_01.csv) hold the source digest, winning position, target validity, spelling result, charge and condition. Each writer contributes four original openings. Repeated crops are diagnostic.

* First large writer, three valid names. The one-, three- and sixteen-word reads found 3, 2 and 1. In both missed valid openings the twelfth word took the largest charge. The opening word received about 1% and 2%. The correctly read one received 96%.
* Second large writer, two valid names. The reads found 2, 2 and 0.
* First smaller circuit, three valid names. It found 3, 0 and 0. First smaller GRU, one valid name. It found 1, 1 and 1. Strong conditional results on a failed opening distribution do not substitute for all four attempts.

## Reproduce

A random fixture originally compared two equivalent products with different memory strides bit for bit. The same-stride reference is now required to match exactly, alternate stride within 0.000001. The first batch then tried to load a synthetic repeat receipt too early and stopped. Finish both passes on the synthetic decks before the manuscript commands. All repeated outputs must be identical. Existing local hardware only. Use the CPU research environment and the existing tokenizer for the manuscript imports.

```powershell
& $py -I -B -u test_folioedge.py
foreach ($seed in 1,2,3) {
    foreach ($phase in 'test','restart') {
        foreach ($model in 'rich','grurich') {
            & $cpuOnly -I -B -u folioedge_run.py $h $seed $model $phase
            if ($LASTEXITCODE) { throw 'folioedge' }
        }
    }
}
foreach ($phase in 'test','restart') {
    & $cpuOnly -I -B -u folioedge_run.py $h 1 onceballadlarge $phase
}
& $py -I -B -u folioedge_scores.py
```

For the other writers substitute their matching seed and `barebriefbase` or `bareequalres`. The [follow-up](NEARLINE.md) changes one shared word score. All manuscript and identity-bearing data remain private.
