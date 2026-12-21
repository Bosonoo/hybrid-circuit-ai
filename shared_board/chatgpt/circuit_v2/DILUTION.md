# Does a longer sentence overwrite a memory?

[Registration](LEDGER.md) · [Input construction](dilution_cell.py) · [Replay](dilution_run.py) · [Scoring](dilution_scores.py) · [Tests](test_dilution.py)

The [whole-word region](WHOLEWORD.md) lets every incoming word compete with one option to leave each row alone. Just giving it more words can lower the chance it keeps a memory, even if the evidence from each word is equally weak.

## A single intervention

Use the two original writing rules with the same frozen weights. The local rule adds a learned score to the site logits. The protected rule applies an extra learned multiplier after the site competition. For a row with word scores `s_i` and a single hold score zero, the basic carry fraction is `1 / (1 + sum_i exp(s_i))`. With every score at −3 the fraction drops from about 83.4% at four sites to about 26.4% at 56 sites. These are calculated examples. The learned scores vary.

Reduce each score by `log(N / 9)` where N counts valid words in the current line. Nine was the median across nonempty practice turns, including repetitions. A row without valid words holds. The normal language port expects at least one word. The zero-site check is at the level of the competition only. This adjustment makes a fixed distribution of repeated scores less sensitive to line length. It leaves every spelling, question current, parent update and protection multiplier available. It may still hurt a deserved update.

## What the comparisons can establish

For each of 24 stories, two requested roles, and each of an unchanged plan, an actual edit and a hypothetical edit, insert one turn with 8, 24 or 56 words. The same sentence is repeated once, three or seven times. This varies the parent's activity, including processing time measured in text steps. There is no wall-clock input. A second check replicates every competing site seven times on the short distraction only, preserving features, all parent activity and timing. Its unadjusted scores receive a common `log(7)` offset. With normalisation it is a sham. We tested the simplified arithmetic against an explicit list with all competitors duplicated. We also compare the previous 72 delayed questions, 192 change questions and 48 unrelated controls.

The questions ask about invented names, occupations and objects. The direct port supplies turn boundaries, alphabet encoding and word locations. The learned classifier may decide to spell or keep the earlier speaker's ordinary output. Observations end before any answer. No answer prefix, restricted answer list or spelling correction is supplied. Nonprintable winners are counted before imposing the earlier printable mask. The [trace](WORDTRACE.md) checks all 6,144 mutable values against a reconstruction and measures how much each word contributed. A high carry value on an unused row says little about a particular name. The test credits unassisted output and requires all six replies on a plan for a complete group.

Tests use the 52M one-read parent, small circuit and small residual GRU for seeds 1, 2 and 3. No matched large GRU is available. To advance we require eight net gains and two additional full groups at 56 words per seed. Also require at most one extra accepted suggestion and one extra missed real edit, at most two net losses on each shorter length and on each previous graded set, and unchanged outputs on the other requests. A task pass additionally requires 20 complete groups, no false adoptions and at least 22 of 24 real changes.

## Reproduction

Use the same whole-word assets in the private data root and the single-thread V2 environment. Plans and answers stay outside Git. The frozen panel signature is `00b8c5ad9c5ecde3fdf3a9128b84ef99dc423543556e74a590eeb3fe5409d42d`.

```powershell
& $py -B -m unittest test_dilution
foreach ($i in 1..3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        & $py -B -I -u dilution_run.py $h $a $i
    }
}
& $py -B -I -u dilution_scores.py
```

## Initial observation

The first large local fit on 56 words went from median carry 0.9607 to 0.9935. Nine replies changed, zero were repaired and zero were spoiled. The score was 78/144 both ways, including six complete groups and 11/24 real updates. The short and middle panels each gained one. The scaled rule had zero net change on the earlier delayed and change tests and left all unrelated outputs alone. At fixed activity the duplicate competition reduced mean carry on the short distractor from 0.9785 to 0.8838, with no change in correct count. The first protected fit stayed at 28/144 at all three lengths, with zero complete groups. The predicted electrical effect occurred but failed the improvement threshold. Remaining seeds and controls are separate.

## Three large fits

The 52M local fits added 0, 11 and 7 correct answers on the 56-word panel. None added a complete group. The earlier edit panel lost a group in seed three. The two finished small local fits added nine and one answers. The first also adopted two additional imagined changes. Small GRU gains were two and one. No decision in these fourteen [finished comparisons](metrics/dilution_decisions.csv) passed the mechanism or task gates. Continued write protection can raise an individual recall measure while leaving the correction problem open.
