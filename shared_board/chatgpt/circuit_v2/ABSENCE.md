# What should the circuit say when the file is empty?

[Registration](LEDGER.md) • [Original simulated desk](NOTEPAD.md) • [Learning](absence_fit.py) • [Physical trials](absence_continue.py) • [Scoring](absence_scores.py)

A blank page and a page on which somebody has actually typed “blank” need different responses. The owner might also have changed their mind since the note was made. When asked about the current fact after looking in the file the circuit must still give the corrected word.

## The specific failure

The first small circuit with practice on its own documents recognised all 24 displayed swapped words on the familiar diagnostic and none of the 24 blank files. It still knew the current fact on all 24 final questions after that empty page when given the right previous reply. The last 96 training batches had 449 sign-pattern errors over 6,054 word targets. The final gradient on the candidate for absence was below 0.0000000001 on both lessons. These last two observations suggested an underused read without establishing it. The new measurement counts the read current and sign-pattern errors separately for the 96 absent documents, 288 printed documents and all memory replies in 384 practice histories.

## A controlled change to the original lesson

Start with each trained `own` fit, including the residual GRU and the 52M circuit. Keep the parent, added word-writing region, hand and optical components frozen except for **289 coefficients already present**. These are the 96-input read contact and bias, and one learned 192-current value. No switch in the executable policy supplies the word for absence. The diagnostic and physical tasks use the same learned response pathway, ordinary language currents and output mask for every word.

The remaining 32 rows have logits `a` and weighted spelling `s`. Against them a learned read logit `u` competes. The following is an algebraic rewrite of the original 33-way mixture. It allows the frozen part to be computed once for each practice turn.

```text
w = sigmoid(u − logsumexp(a))
spelling = (1 − w) × s + w × tanh(value)
```

Check the cache against the original network and both fitted networks, maximum error 0.00002. Each turn consumes teacher-confirmed earlier replies during practice. A future output cannot change an earlier observation. Between fits check cache identity and the bitwise identity of all unselected parameters.

|Setting|What receives credit|
|---|---|
|own|Original network, unchanged.|
|plain|The previous word objective on the same cached practice histories.|
|label|The same word objective plus binary cross entropy on the logit difference. The extra training label is positive for the empty file and negative for every other word reply.|

The optical front end already reports whether it resolved any characters. Only the extra supervision is new. At test time there is no source flag for the answer, or privileged empty/nonempty target. The fixed alphabet, calibrated owner strip, page layout, marker, receipt, release logic, end delimiter and choice of a single word for an empty file are inherited assumptions. A correctly generated response here would not show that a conversational companion generally knows when its evidence is inadequate.

## Independent evidence

* Deck hash `undefined`. The fresh diagnostic has 24 new accounts, each shown its original word, an alternate file and a blank page on separate continuations. Of the 24 alternate documents twelve contain new invented words. The other twelve contain ordinary strings like “absent” or “uncertain”. One appeared in earlier prompts. None was an earlier target word in the NOTEPAD course. Existing parents may have encountered any ordinary word.
* The examiner supplies all earlier correct routes and responses in the diagnostic, then grades each next answer by literal generation through stop. The three bodies see the same 24 paired accounts. The new screen also checks whether the displayed word or the empty document spoils the later question about the updated fact. An unrequested choice, a wrong route and a wrong answer have separate counts.
* The original physical comparison uses both 24-account panels, actual switched files supplied by the other member of each pair, no typing assistance, simulated screen and keyboard interventions unchanged. Rerun the label fit against the original `own` course. Continue reporting every missed launch and blocked history. The plain adaptation is an exposure control on the assisted screen. No physical advantage claim relative to it.
* The registered blank-file gain is at least 18/24 over **each** comparison. Require at least 22/24 for the word, the blank and both later answers, with at most one additional error on the latter three nonblank skills and no additional unwanted proposals. The original, separate physical visit and restart requirements still apply.

## Reproduction

After NOTEPAD, run the following from the V2 directory. The trainer selects the same practice histories and their order deterministically. All new fits use the local CPU. The generated replies, waveforms and checkpoints are private.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -I -B -u absence_cases.py
& $py -B -m unittest test_absence test_absence_scores
foreach ($i in 1..3) {
    foreach ($f in 'barebriefbase','bareequalres','onceballadlarge') {
        & $py -I -B -u absence_fit.py $h $f $i
        foreach ($phase in 'assist','live','verify') {
            & $py -I -B -u absence_continue.py $h $f $i $phase
        }
    }
}
& $py -I -B -u absence_scores.py
```

The 1,024 AdamW steps use 24 full histories at once, 64 passes, rate 0.015, betas 0.9 and 0.98, norm limit 1 and decay 0.002. The actual learning paths must match the saved optimiser state at 100 on updates 101 through 110. The simulated history test separately restores a numerical model state in a new process.

## First stopped evaluation • loader correction

On the small circuit's first seed, [the first command](absence_run.py) generated the three parent diagnostics before its loader raised a size error on the plain adaptation. The flat file contained the expected 57,054 coefficients. The shared loader compares its byte count to the number of trainable entries. The interface had correctly frozen all parameters after loading the parent, leaving zero for that comparison. No new-model response was obtained from this stopped command. The first-seed training checks on 96 blank, 288 printed and 960 memory replies were unaffected.

[The corrected command](absence_continue.py) reads a fresh copy of the same registered coefficients, freezes it, verifies the full receipt, compares all protected tensors and replaces the existing region before inference. There is no second region during answering. It checks and reuses the saved parent evidence. The practice, fitted parameters, inputs, deadlines and success criteria did not change. Both command versions and the failed attempt are retained.

## The first small circuit after the lesson

[Practice](metrics/absence_practice.csv) • [Different examples](metrics/absence_fresh.csv) • [Physical comparison](metrics/absence_decisions.csv)

Both the original and equally long plain lesson got 0 of 96 blank examples during practice and 0 of 24 on the new questions. Adding the label brought practice to 96 and held questions to 17, short of the 18 predicted. Only 13 of the 24 also chose the correct action. All three versions got the printed answers 24/24 and the later memory question 20/24. The practice check includes 288 printed replies and 960 memory replies.

In the physical follow-up, blank answers went from 0 to 16 on familiar wording and 0 to 6 on unfamiliar wording. Complete histories went from zero to 12 of 24 on the familiar questions. They stayed at zero on the reworded ones. The same [hand with optical continuity](AFTERIMAGE.md) tests a separate cause of failures. Only seed one of the small circuit is described here.

## The full comparison

Each entry below is a count out of 24 per fit in seed order. In the [separate blank exercise](metrics/absence_fresh.csv), the two circuit families scored zero without the special label. The GRU already answered 24 / 0 / 0 correctly. The equally long plain lesson left those results unchanged.

| Family | Correct blank reply after teaching | Also chose correctly on blank | Correct printed word | After blank, earlier fact | Complete physical visit, usual wording | Complete physical visit, new wording |
|---|---|---|---|---|---|---|
| 52M | 24 / 24 / 19 | 23 / 24 / 17 | 24 / 24 / 24 | 21 / 19 / 20 | 8 / 4 / 5 | 0 / 1 / 0 |
| Small | 17 / 23 / 24 | 13 / 22 / 16 | 24 / 24 / 24 | 20 / 24 / 24 | 12 / 0 / 2 | 0 / 0 / 0 |
| GRU | 24 / 24 / 24 | 21 / 16 / 24 | 24 / 23 / 24 | 18 / 24 / 24 | 8 / 9 / 10 | 1 / 1 / 0 |

Only seeds two and three of the small circuit and GRU passed the [isolated contrast](metrics/absence_contrast.csv). The blank improvement forecast missed small seed one, and missed the GRU seed one ceiling. For the 52M model each seed was already below the absolute retention requirement. No physical panel passed. Under [familiar wording](metrics/absence_decisions.csv) the number of restorable states ranged from 16 to 24 per fit. A missed edit can leave no state at that point. The fresh process replayed only the states reached. Trials that failed to get that far remain in the denominator. See [what happens if the hand can use recently hidden pixels](AFTERIMAGE.md).
