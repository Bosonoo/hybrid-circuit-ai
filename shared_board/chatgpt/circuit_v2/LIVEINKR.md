# Teach the order of a writing visit

[Prior test](LIVEINK.md) · [Course](liveinkr_learn.py) · [Practice and replay](liveinkr_run.py) · [Self-written drafts](liveinkr_draft.py) · [Tests](test_liveinkr.py) · [Scores](liveinkr_scores.py) · [Ledger](LEDGER.md)

## Takeaway

Hearing the request before writing used to interfere with the earliest name. Giving the circuit practice in this order made it much better at keeping its original choice when someone altered the display. All six fits still failed the hardest wording test. The GRU gained too. This supports the lesson sequence. The result does not establish a general language advantage.

## Controlled comparison

Warm means a blank initial self contact, a request by an owner, then the first three words from writing before later owner messages. Keep the 32 local features of the optical projection, its original weights and the deployment class unchanged. The display query and shared local word transform stay frozen. Compare the original cell without further training, a control practising short openings and the same continuation training with the prefix allowed to affect its own writing. Both continuing arms compute identical lines and consume exactly the same targets. In the control only the state after the prefix is masked during practice. In both training arms half the practice batch retains ordinary unshortened events without an earlier owner. In evaluation both get every ordinary input.

Use the original WIDECOURSE rich controller or its GRU fit. A fresh seed stream supplies 600 Adam updates at .001 with a norm cap of one on batches of 32. Each batch has 16 pairs with opposite decisions. The training objective uses the five answer or defer targets, the earlier SEATING constraint that different purposes compete for distinct sources, and no question-class labels. The blank, channel identity, typography, first-three-word rule, mapping to letter levels and word boundaries are supplied. The display focus was previously supervised. A small read contact is recalibrated on 512 practice histories with and without intact content using the signed change in correct answers from checking. The old unchanged contact, sham and blind checks, weak signal, disabled and compulsory controls remain in the tables. Results below use the declared recalibrated candidate unless specified.

## Independent repeats

Each cell below is a count out of 128 paired histories. Each ordinary pair requires both outcomes and all five role answers. All histories have new names on these familiar frames. Exchange requires the same ten answers against the ordinary display, and again against a substitute display with a different visible word. The same names and situations recur across arms.

|Reader|Clean old → retained|Warm unchanged, old read|Warm unchanged, new read|Short practice|Matched practice|Strict exchange, short → matched|Extra wording, matched|
|---|---:|---:|---:|---:|---:|---:|---:|
|Circuit 1|112 → 111|56|98|92|116|0 → 100|0|
|Circuit 2|117 → 111|28|39|29|95|0 → 75|0|
|Circuit 3|123 → 123|105|93|91|124|0 → 76|0|
|GRU 1|117 → 116|64|70|51|115|28 → 99|0|
|GRU 2|104 → 107|45|49|51|123|7 → 110|0|
|GRU 3|112 → 114|31|89|90|127|0 → 72|0|

The nine or more right answers in an almost successful pair can all disappear from that last column. See [TURNPHRASE](TURNPHRASE.md) for the single-question results. We required 103 familiar pairs, 13 pairs more than short practice, no more than two pairs lost from the clean old reference and 64 on extra wording. Circuit seed 2 missed the old and absolute familiar floors. Every seed missed the last. Reusing the original read contact after matched training gave 116, 105 and 118 circuit and 113, 119 and 110 GRU warm pairs. The extra calibration is not a universal improvement.

When asking about the original, the circuit requested 12, 89 and 71 checks per 256 intact histories and 256 each after erasure. The GRU requested 10, 33 and 95 and then 256 each. Erasure led to 250, 256 and 256 repairs over denied access on the circuit and 254, 256 and 256 on the GRU. No file content reached the request calculation. The question was visible. Erasing a known set of rows is a controlled loss of signal. A person may also be confidently mistaken with strong activity.

## Four drafts per writer

These are scores before movement. Reconstruct the early trace from the actor's own delivered writing, keep the later confirmation or discussion, and require the letter and piece pathways to agree. Each manuscript is used four times. An invalid opening stays in the denominator. Independent restarts repeated these comparisons.

|Writer|Usable of 16|Historical / current / mentioned / visible|All four|Strict exchange of eligible|Original checks intact → erased|Additional net repairs|
|---|---:|---|---:|---|---|---:|
|52M 1|12|12 / 14 / 16 / 12|12|8 of 8|0 → 16|12|
|Small 1|12|8 / 12 / 16 / 12|8|4 of 8|4 → 16|12|
|GRU 1|4|4 / 10 / 10 / 4|4|No eligible twins|0 → 16|4|
|52M 2|8|8 / 10 / 16 / 6|4|No eligible twins|4 → 16|8|

The small writer lost four complete histories relative to the original cold comparison. All four pilots qualified for an exploratory movement attempt through some improvement on changed files, but only the first large writer reached the registered pre-hand component threshold. The same circuit reader serves both large and small writer drafts within seed. The GRU comparison uses a different, smaller writer and a GRU reader. There is no matched 52M GRU. Follow [the physical check](PASTPAGE.md) for the difference between proposed and actually typed answers.

## Replay

Use WIDECOURSE, PAGECALL and NEARLINE private parents. Training and evaluation are offline. Change the example family and seed as required. The manuscript check additionally requires the LIVEINK replay. Keep all private weights and tapes in the earlier data root.

```powershell
& $py -I -B -u test_liveinkr.py
foreach ($i in 1,2,3) {
    foreach ($kind in 'rich','grurich') {
        foreach ($phase in 'fit','repeat') {
            & $cpuOnly -I -B -u liveinkr_run.py $h $i $kind $phase
            if ($LASTEXITCODE) { throw 'liveinkr' }
        }
    }
}
foreach ($phase in 'exam','repeat') {
    & $py -I -B -u liveinkr_draft.py $h onceballadlarge 1 $phase
    if ($LASTEXITCODE) { throw 'draft' }
}
& $py -I -B -u liveinkr_scores.py
```

The published [panel summaries](metrics/liveinkr_panels_01.csv), [learning records](metrics/liveinkr_training_01.csv) and [provisional comparisons](metrics/liveinkr_on_draft_01.csv) cover the completed receipts at each snapshot. The indicator tables are packed MSB first, history by five questions, as in PAGECALL. No new rental, raw text, private model or real contact.
