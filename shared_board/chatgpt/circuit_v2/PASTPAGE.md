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
