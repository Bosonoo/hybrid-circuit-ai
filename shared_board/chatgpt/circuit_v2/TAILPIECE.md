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

## A complete name and a failed originality test

We chose **one story after seeing the spelling change**, visit 3 from seed 1 of the large SPINDLE circuit. The separate [selected-case audit](tailpress_focus_scores.py) measures the delivered writing, and verifies the earlier scan against QUARTODESK. Each scan searches the complete seed-matched lesson stream and marks all words covered by any contiguous match of eight or more words. Overlapping matches count each covered word once. These are lower bounds on reuse from all possible sources. An unmarked span is not necessarily new.

| Measured in the simulator | Original | Selective endings |
|---|---:|---:|
| Words delivered | 1,272 | 1,728 |
| Full name / shortened form | 0 / 22 | 27 / 0 |
| Exact source coverage across three streams | 1,236 (97.2%) | 1,456 (84.3%) |
| Longest shared stretch | 152 | 152 |
| Repeated eight-word windows within the draft | 0 of 1,265 | 91 of 1,721 |
| Characters typed | 6,579 | 8,732 |
| Dropped key attempts | 66 | 88 |
| Ticks spent on the draft | 297,826 | 394,704 |
| Follow-up requirements met | 5 of 7 | 7 of 7 |
| Independent controls passed | 0 of 3 | 0 of 3 |

Both drafts fail both reuse limits. The revised draft had 1,456 words covered by SPINDLE, 66 by ORCHARD and none by REFRAIN. The union equalled the first count. ORCHARD is also a comparison corpus, not a direct training stream for this writer. No inference about subjective intent follows from spelling, fluency or length.

The revised visit required 397,216 ticks across all branches. The actor saw the RGB surface through the existing specialised visual reader, menu, spelling and key mechanisms. The examiner opened the matched direct answer only after the physical branch ran. The fixed display format, known alphabet, test menu and device rules limit this test to the controlled desk. In the first selected local viewer the source line expected a single receipt and failed on three separate scans. The [updated renderer](tailpress_page.py) uses the active course's own receipt, without changing any scores. Chromium offline then reproduced 70 reference frames pixel for pixel, all 11 turn endings, failed-key and submit controls, source highlights and five viewport widths with no network requests. The private render contains long text and stays out of Git.

Rebuild from the earlier QUARTODESK, TAILPIECE and TAILPRESS records with the lesson streams, visual assets and local weights available. The full 144-story scan is a further comparison once all six fits for the seed finish. `checked_full_scan` records whether that cross-check has happened. This selection is excluded from any independent replication count.

```powershell
& $py -I -B -u tailpress_page.py $h
& $py -I -B tailpress_focus_check.py $h --node $node --chrome $chromium
& $py -I -B tailpress_focus_scores.py
```

The browser check uses Playwright and a locally installed Chromium browser. Only the locally generated document is loaded. Browser requests fail closed.

## First four physical visits together

[Four receipts](metrics/tailpress_stories.csv) and [their joint decision](metrics/tailpress_decisions.csv) cover 955,191 simulated ticks on the first large SPINDLE checkpoint. All four drafts were delivered. In case order they contained 1,750, 54, 1,367 and 1,728 words. Both improvements to early full-name mentions carried over to actual typing. Five earlier correct requirements outside the draft were lost (2 / 2 / 1 / 0), and no request to wait, stay quiet or handle the unrelated control succeeded. This fails the retention requirement. All four still count. The 54-word draft matters as much as the long ones. Broader comparison with the full source bank was pending when this first row was recorded.

At the same cutoff none of the thirteen [short-transfer rows](metrics/tailpiece_transfer.csv) had a single complete paired group. This matters because a gain in one name is of limited use if the related item is missing or the assistant also makes an edit that was only discussed.

## All short-transfer decisions

Across 18 combinations of body, seed and course there were **zero** complete opposed groups. In each group both directions and all three follow-ups needed the requested name and the neighbouring object. There were 12 groups in each fit. The 52M SPINDLE gave the requested name on 33 / 36 / 36 of 72 individual continuations. It gave the other name on 25 / 25 / 26 of the 48 continuations where the change had not been authorised. ORCHARD large gave the requested name 33 / 35 / 37 and the competing name 24 / 25 / 25 times on the corresponding tests. See [individual decisions](metrics/tailpiece_transfer.csv) and [timing alternatives](metrics/tailpiece_pairs.csv).

In the [first twelve direct writing comparisons](metrics/tailpiece_writing.csv), through seed two, selective reading added 33 early mentions without losing an earlier one. It also lost 42 previously correct follow-up requirements across these repeated drafts. The other timing conditions are part of the table. None earned a full visit. Seed three was awaiting the source scan at this cutoff. Separately, the first three completed physical comparisons include twelve actual writing visits. All three failed the full decision. The first large ORCHARD course transported both early gains and lost zero follow-up requirements. It still had zero fully qualified visits. [Physical evidence](metrics/tailpress_decisions.csv).

## All three direct writing comparisons

[Selection results](metrics/tailpiece_writing.csv) cover all 18 groups across both courses. With selective timing the circuit and controls together added 49 early mentions without losing an earlier one, but lost 58 previously correct follow-up requirements. None of the groups qualified. One individual visit met the previous completion check, the 52M ORCHARD seed 3, index 2. Its [physical counterpart](metrics/tailpress_stories.csv) retained delivery and the [draft](metrics/tailpiece_stories.csv) had zero overlap of eight consecutive words with the three courses in the audit. The requested name appeared 146 times in 1,495 words. The direct test measures name and item presence, occupation, bounds on phrase reuse and a set of answers. A close reading is essential here.

A review of the local delivered text, verified against the physical receipt, counted 1,203 distinct four-word sequences among 1,492. A single four-word sequence recurred 21 times. The protagonist changed gender and played multiple parts in the same exchange. A long passage drifted away from the requested object, and the ending repeated incompatible locations. This is a negative fluency result. The old completion rule remains unchanged. See [NARRATOR](NARRATOR.md) for a different set of requests and a direct test of variety. No private prose or local document is distributed.

## All eighteen physical comparisons

The [final physical records](metrics/tailpress_decisions.csv) cover 72 assigned visits. Sixty-five delivered a draft to the right place. Across the 18 groups there were 52 losses of earlier follow-up requirements, one new wrong-surface incident and one new bad press compared with the old hands. These last counts can overlap. Two visits met the answer checks and one survived the measured source and content checks. All 18 groups failed. This remains a negative result.

The 52M SPINDLE course had 9,908 of 11,824 covered words in runs matching at least eight consecutive practice words. ORCHARD had 431 of 9,063. The denominator includes only the drafts measured for overlap, including 845 fewer words than the total produced in SPINDLE. ORCHARD had four, four and four correct deliveries in the three seeds. Its one qualified visit had 7,402 typed characters with 75 missed keys retried. Low sharing with practice did not prevent the repetition and contradictions described above.
