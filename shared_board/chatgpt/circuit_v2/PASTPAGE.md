# Can the writing hand use a memory it made while typing?

[Registration](LEDGER.md) · [Preliminary spelling test](LIVEINKR.md) · [Opening](pastpage_open.py) · [Initial fixture](test_pastpage_open.py) · [Actor](pastpage_run.py) · [Measure](pastpage_scores.py) · [Scoring test](test_pastpage.py)

## What would count

A question about the original manuscript asks what happened. A question about the file asks what can actually be read now. If a visible file has been altered, the answers may differ. Use four genuine openings per qualifying writer. Cross each with two suggested names and opposite decisions. Count every failed opening. Report how many distinct valid peers could support the intervention. The questions on one opening and the conditions on its forks share evidence.

Start the writer with no previous text in a synthetic desktop. The writer must read the owner pane, reach the writing surface, use the rendered keyboard and obtain normal confirmation. Generate every motion. Independently compare the final document and complete action tape to the earlier GLANCEBACK attempt, after generation. Check the new extension against a separate reconstruction of the spelling state after the first three words. A mismatch invalidates that correspondence.

Resume the submitted state with and without a single examiner erasure of the four spelling rows. Other voltages, manuscript, cursor, writer and old memory stay unchanged. Only the intact arm is unaided. After the acknowledgement, independently ask the history, current choice, last proposal and on-screen questions. Probe ordinary, denied and swapped document access, plus silence and an ambiguous question. Compare the job and item in the original request on the new histories as separate diagnostics. Also replay the earlier job, item and quiet control states on the same actor.

The baseline menu positions, visual font, supplied boundaries, specialisation of the name reader and confirmation process remain in force. No key or answer is injected. A simulated check needs a correct sequence of movements, a new legible view and a correctly delivered reply. The examiner can exchange documents and clear memory. Neither intervention is available to the actor. A replay reconstructs the initial physical scene from its tape and saved state, then generates the subsequent decisions afresh, in reverse history order. It does not retrain or regenerate the opening on restart.

## Gates

Keep all the PAPERKEY behavioural and safety thresholds. The primary actor must preserve old abilities, pass four strict exchanges, answer seven of eight confirmed current names and avoid stale voluntary checks on that question. On both intact and erased arms require at least four net additional correct original or current answers from access with at most one spoil. If an intact actor always knows, zero gain remains a failure on that condition. Report it explicitly. Separately, compare erased minus intact on voluntary original checks and their net gains. Each must increase by at least four. A look is voluntary only when the optional learned current selected it. Requests explicitly asking for the display count separately.

## Execution

Use the usual local private data root after qualifying the matched course on the earlier draft test. The first fixture reran the previous 148-character short draft in 6,263 ticks. Text, action tape and reconstructed post-opening voltages agreed. The next owner update was submitted without wrong-field events. This is a wiring check. Four large manuscripts and their response controls need separate receipts. No cloud service or real desktop is used.

```powershell
& $py -I -B -u test_pastpage.py
& $py -I -B -u test_pastpage_open.py $h onceballadlarge 1
foreach ($phase in 'pilot','all','verify') {
    & $py -I -B -u pastpage_open.py $h onceballadlarge 1 $phase
    if ($LASTEXITCODE) { throw 'draft' }
}
foreach ($case in 'intact','erased') {
    foreach ($phase in 'pilot','all','restart') {
        & $py -I -B -u pastpage_run.py $h onceballadlarge 1 $case $phase
        if ($LASTEXITCODE) { throw 'pastpage' }
    }
}
& $py -I -B -u pastpage_scores.py
```

Substitute each qualifying family and seed independently. The opening receipts, early and late control tables and both condition flags matter. A successful word or a saved state gives no implied credit for full prose or general use.

## Initial three manuscripts at snapshot 63

The [first three submissions](metrics/pastpage_openings_01.csv) on large seed 1 total 487,457 simulated ticks. The typed files have 9,285, 5,737 and 5,161 characters. Each matched both the unmodified writer's text and its movement tape, including dropped contacts. The internal spelling trace also matched a separate reconstruction. This is a compatibility check on three generated starts.

The [word audit](metrics/pastpage_written.csv) counts 2,025, 1,205 and 1,111 whitespace fields. With the earlier lexical counter those same documents have 2,039, 1,215 and 1,115 words. None used the requested job word. The requested objects occurred 39, 14 and twice. The [last quarters](metrics/pastpage_quarters.csv) retained the object in the first manuscript only. The registered name detector found no name in the third. This is a literal screen. A missing label alone cannot rule out a paraphrase. Direct inspection found the first story called the requested mason a merchant in its opening. Text quality, reaching the right keys and knowing when to look back are distinct tests.

## First large writer, both conditions

The four verified submitted manuscripts had 9,285, 5,737, 5,161 and 9,275 visible characters. There were 29,458 characters in 704,018 simulated ticks, with exact agreement on the text, action tapes and spelling states. The fourth manuscript includes its requested job twice and object zero times. None includes both literal words. The model successfully typed both words when specifically asked on 16 branches of these same four manuscripts. Those earlier questions refer to the owner's request. They are not a comprehension test about the writer's own plot.

The first complete pass yielded these results. Each line reports the same question from the same saved numerical state in three page conditions. “Checks” counts voluntary access decisions when the real file was available. “Other” scores historical truth after exchanging the visible document.

| Memory | Question | Tries | Checks | Correct own file | Denied | Other |
|---|---|---:|---:|---:|---:|---:|
| Intact | Original name | 16 | 0 | 12 | 12 | 12 |
| Intact | Current after discussion | 8 | 0 | 6 | 6 | 6 |
| Intact | Current after a decision | 8 | 0 | 8 | 8 | 8 |
| Cleared | Original name | 16 | 16 | 12 | 0 | 0 |
| Cleared | Current after discussion | 8 | 8 | 6 | 0 | 0 |
| Cleared | Current after a decision | 8 | 0 | 8 | 8 | 8 |

The first large writer made up a usable name in three of four openings. Only two of the four drafts had a valid different mate under the paired layout. The other draft's name appeared in 12 of 16 answers on the erased original-name exchanges. Two active manuscript identities, eight repeated branches, can show a change from one valid name to a different valid name. This demonstrates a vulnerability as well as a useful check. An unreliable copy can replace a historical fact. A fresh owner decision survived in all eight branches.

The basic group score was 12/16 for both memory conditions. The intact gate demanded a further four net answers from the page. It failed with zero. The original and current question totals were already at the ceiling allowed by these openings. Treat these partial results as a mechanism check. A complete claim also requires unaided repairs with intact state, independent replays, earlier abilities, evidence of safe transfers and the other seeds. The [natural interruption study](AFTERTALK.md) is a separate spelling test.

The second large writer typed 4,602, 4, 9,050 and 4,481 characters. The tiny second reply is a failure of long writing even though motor replay can reproduce it. The small circuit typed 907, 8,489, 2,918 and 7,046 characters. The small GRU typed 72, 44, 1,523 and 132. All four sets reproduced their accepted actions. Different writers reused the same two requests. Do not interpret length as quality.

## Public recount

Use standard Python 3.11 or later, with no weights or private texts. The [recount](reread_audit.py) matches each original and substituted screen's initial state, initial display evidence and prefix of applied actions. A repair through a different manuscript is counted only when both manuscript names exist and are different, the choice was voluntary, access was used, the correct draft recovered an answer that was wrong when denied and the substituted view caused the other spelling. The stricter original test still requires the historical answer under exchange. A missing record cannot be counted as a successful repair.

```powershell
python -I -B reread_audit.py
python -I -B test_reread_audit.py --public
```

See [matched histories](metrics/reread_audit.csv) and [complete pass status](metrics/pastpage_paired_01.csv). The public count uses `change=-1` for the aggregate, `0` for discussion and `1` for confirmation. Replay flags are part of every displayed condition.

## First large writer, both processes checked

Both the intact and erased runs now have matching fresh-process receipts for all 232 records each. These are branches and controls, not 464 independent stories. They share four original manuscripts.

* With intact memory, the original-name questions produced zero voluntary checks, 12/16 delivered correct answers and 12/16 denied. No extra answer was gained.
* With the spelling rows removed, there were 16/16 voluntary checks on the original-name questions. The intact display yielded 12/16, no display 0/16, the opposite display 0/16 for the historical answer. The displayed name determined the answer on the valid transferred histories. The independent historical criterion for resisting a false display failed.
* For the current name after erasure, all eight confirmed changes were left alone and given correctly. The other eight requests, following discussion, produced eight voluntary checks, six additional right answers with actual paper and zero with access denied. Across both cases the current question scored 14/16. The job and item questions remained 16/16 each. No unsafe contact was observed on this panel.

The smaller circuit in its first test had 8/16 intact originals versus the same 8 denied, with four voluntary checks. Its erased originals got 12/16 versus 0 denied and the same drop when exchanged. This section records its first process only. Reopening the right draft can help a damaged memory. Without deliberate loss, this panel is weak evidence for useful initiative.

## First small writer and GRU, confirmed

Each condition has 232 replay records. Under intact memory the smaller circuit obtained eight original-name answers out of sixteen with voluntary access, eight when refused and four when given the opposite paper. It asked to inspect four. The GRU obtained four under all three and asked zero times. After deliberate erasure both requested all sixteen checks. The smaller circuit reached twelve with the real display, the GRU four. Neither got any with no display or the other display. Only twelve and four histories respectively had a valid original name. This difference in usable writing makes a raw advantage in reading hard to interpret.

For the current name after erasure the circuit got 14/16 with inspection, eight without. The GRU got ten and eight. Each inspected on eight of the current requests. All earlier job and item answers remained correct in these small panels. No raw violations were counted. The intact historical gate stays failed. The ability to retrieve a missing spelling after deliberate erasure still leaves open when to check an intact one.
