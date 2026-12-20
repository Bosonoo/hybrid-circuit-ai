# What if the story gets only the end of the name wrong?

[Word contacts](LIGATURE.md) · [Audit](tailpiece_audit.py) · [New cases](tailpiece_cases.py) · [Writer](tailpiece_run.py) · [Source matching](tailpiece_match.py) · [Grades](tailpiece_scores.py)

Across the six 52M bodies and courses in [QUARTODESK](QUARTO_DESK.md), the old physical drafts contained Velrin or Penlya where requested in 12/12 cases. In the other 12 cases there were no full mentions of Suvell or Tovek. Eleven contained any writing at all. All eleven used Suve or Tove as an isolated word. The direct controls, where no hand was needed, used those shortened versions in all twelve. The [recount](metrics/tailpiece_previous.csv) verifies both sets of recorded text hashes. This retrospective observation concerns two pairs of requests.

## Test of a fixed rule on a different problem

For every frozen writer, let pieces of the incoming word set up 96 contacts. On hearing the next piece, adjust a 96 by 64 matrix so that the earlier contacts retrieve a signed pattern for this piece. When generating a reply, the matrix supplies currents for possible **continuations** of a word that the model has already started. It cannot supply the first piece. All histories keep the same number of state variables. Compare suppressing the return, recording every end, recording only ends after multiple pieces, using the previous word to determine this, never recording an end and misaligning the read contacts. Gain 32, coupling 0.85, threshold 0.55, fixed wiring seed 7460091. It is a designed update with no new fit, test labels or name list. Earlier language teachers, the fixed codec, speaker boundaries and a restriction to printable outputs still apply.

Use all three seeds, SPINDLE and ORCHARD practice, the 52M and small circuits and the small residual GRU. The large circuit has no matched large GRU here. Temperature 0.60 with a shared initial draw per seed. We require exact identical first-piece samples and no changes to stored word contacts while answering. After the first generation step, test a serialised copy for identical activity. For the four old visits require identical direct replies to the original bypass when return is suppressed. Free story limit 4,096 contacts and no answer replacement. [Compare words in training passages](tailpiece_match.py) before any originality claim.

### Harder than remembering a single spelling

Generate 24 pairs where the shorter spelling is a valid complete name and the longer shares all the same pieces plus one. The relation holds after a space too. Scan all three recorded practice streams for three seeds. Of 11,260,409 nonempty decoded fragments, none contained a whole candidate name or exactly matched a new complete question or statement. Take the first twelve pairs. The older interruption is intentionally reused. Earlier pretraining and familiar fragments remain possible.

Teach one name in a short story request, include an interruption, then leave it alone, actually change it or discuss the change without authorising it. Reverse long and short assignments. On independent continuations, ask for the name, ask for the protected object and ask for an opening line including the current name. Count a stopped response within 24 contacts only. Require single-word replies and at least three words for a line containing the right name without its rival. A pair needs all six names **and** six objects. The stricter count also needs all six lines. A shortened response to a correction to a shorter name can be the correct outcome.

Before evaluation we required 9/12 pairs, 6/12 with lines, at least two additional pairs over no return, lag and turned, and no loss on protected objects or short corrections or increase in unauthorised renames. Require two extra short corrections over never writing ends to credit the selective boundary itself. Both courses must pass separately. See [case audit](metrics/tailpiece_audit.csv), [short questions](metrics/tailpiece_short.csv), [joint results](metrics/tailpiece_transfer.csv) and [individual drafts](metrics/tailpiece_stories.csv). Missing final scores mean work was incomplete at the reporting cutoff.

## First large seed

|Course and rule|Exact names /72|Exact objects /72|Opening lines /72|Short corrections /12|Long corrections /12|Unauthorised renames /48|
|---|---:|---:|---:|---:|---:|---:|
|SPINDLE, muted|26|6|15|11|5|16|
|SPINDLE, selective|33|6|26|11|10|25|
|SPINDLE, no endings|36|6|21|4|10|19|
|ORCHARD, muted|25|5|14|11|5|16|
|ORCHARD, selective|33|5|26|11|10|24|
|ORCHARD, no endings|37|5|20|4|10|18|

Zero complete pairs in all six conditions for each course. The selective update preserved the shorter corrections that the no-end alternative lost. It also promoted more unauthorised changes. Lag matched the selective rule at 33 exact names for both courses. Finishing a name more often can work against following the owner's request.

On the first SPINDLE Tovek story the unmodified 52M model wrote 1,272 words, including 22 isolated short forms and zero full names. Recording all ends yielded 1,535 words with 19 full and two short. Selective endings yielded 1,728 words with 27 full and zero short. Lag and never writing ends each yielded 1,399 words with 16 full and zero short. This is an illustrative transfer of spelling. Without a source scan or independent visits it has no originality or generality credit.

## Transport to the visual desk

[TAILPRESS](tailpress_run.py) repeats the QUARTODESK apparatus with the exact selective condition above. It starts with the proposed demonstration after observing its direct language outcome. All four cases remain scheduled for all bodies and courses. Both active questions and silence must use the same input and action interface. The combined state adds the word links to the old language state. A separate path for deciding where to go reads the same language activity. A three-way supervised head, marked keyboard, optical decoder, supplied speaker markers, hand-trained visual readouts, pressure rules and the old motor system still contribute. The first opening label screen must reproduce all 32 earlier motion tapes exactly. If a draft finishes, its state enters the following question before the two continuations are evaluated. No live control.

The [physical scorer](tailpress_scores.py) consumes a fresh rendering replay, counts new wrong destinations and asks which improved drafts the hand actually delivered. It uses the recent source scan only when the typed draft exactly matches the stopped direct run, in the correct window. Unscanned or partial drafts cannot earn a pass. A pressed mouse in this simulator is an actual event in a generated world. No Windows session has been tested.

## Reproduction

Use the private language root with all three prior lesson streams, the matching checkpoint for each fit, completed QUARTODESK trials and the visual and motor weights. The wording audit checks hashes of those streams. Short answers, stories, private control text, traces and model files stay there.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -B -m unittest test_tailpiece test_tailpress
& $py -I -B -u tailpiece_audit.py $h
foreach ($i in 1..3) {
    foreach ($f in 'balladlarge','briefbase','equalres') {
        foreach ($c in 'spindle','orchard') {
            & $py -I -B -u tailpiece_run.py $h $f $i $c all
            & $py -I -B -u tailpress_run.py $h $f $i $c all
        }
    }
    & $py -I -B -u tailpiece_match.py $h $i
}
& $py -I -B tailpiece_scores.py
& $py -I -B tailpress_scores.py
```

For a partial run use `fresh` then `story` instead of `all` on the direct runner. For the physical replay use the visit number 3, 1, 2 or 0 instead of `all`. Each command verifies earlier completed records. Keep arithmetic and software versions fixed. The direct and physical visits are paired measurements of a single fit.
