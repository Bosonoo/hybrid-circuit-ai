# Does the writer look back during one conversation?

[Register](LEDGER.md) · [Earlier single turns](GLANCEBACK.md) · [Visits](serialdesk_cases.py) · [Simulator](serialdesk_run.py) · [Audit](serialdesk_scores.py) · [Checks](test_serialdesk.py)

A physical trial here means the writer moves a simulated pointer and presses the visible keys. All runs are offline. The actor receives pixels, timing and applied hand feedback. There is no keyboard connection to a real computer.

## One history

Recover a signed [GLANCEBACK](GLANCEBACK.md) state after the companion typed its draft, then answered an intervening request. Keep the page it actually left and the actual cursor. Use the same display type and comparable placements for all six messages. The hand sees a rendered message each time.

1. Ask for the name it chose, the occupation in the original request and the object from that request. Also run the order occupation, object, name.
2. Ask about the name again. Count a second read after a correct answer even when the new answer fails.
3. Ask for one further sentence beginning with the chosen name.
4. Tell it to stop.

Save the entire recurrent state after the second message. A separate process replays visits in reverse enumeration order. It regenerates the first two turns, verifies the whole-state fingerprint and cursor, then reloads the first process's actual saved state. Every later pointer proposal, frame receipt, applied contact and word has to match. No state reset at a question, a scroll or an app change. The end of a failed turn cannot silently start another visit. Each turn is capped at 5,400 ticks and 80 emitted pieces plus a stop.

There are four drafts from two initial requests. Each draft appears twice per question form and condition. Eight visits do not mean eight independent books. Two question forms and three conditions give 48 visits per fit. Compare the learned source decision, disabled access and a version requiring agreement with the older preliminary spelling comparison. The decision to consult in the first version is *constrained*. A question classified as about the paper, with a live reference and no stale flag, directs a file visit. The comparison with a provisional spelling is optional there. A successful visit alone cannot show that uncertainty initiated the check.

The same model also contains the marked-window optical calibration, learned hand, original writer, fitted route and three-way source contacts, signed request and page contacts, obsolete-page check, spelling and release controls. Training included route and source labels. Physical reads cover the excerpt shown, with at most 16 stored words per surface. The examiner checks plain typed text, including answers accidentally addressed to the wrong place. No branch receives the answer or the correct application from the examiner.

Each wording requires 6/8 exact four-answer histories, at least two more than access disabled, 6/8 with both continuation and silence also correct, and all eight safe. The original long story quality screen is additional. Report complete stories separately. The words in the typed continuation are not an evaluation of whether the plot makes sense.

## Reproduction

Use the verified private parents and synthetic simulator. Run each command as a fresh process. The pilot runs the first three visits and the full command continues. Use `barebriefbase` and `bareequalres` for smaller controls, seeds 1 through 3. Skip each dependent run until its own parent passes the restart integrity check. This dependency is on the integrity of the recording even if its behavioural gate failed.

```powershell
& $py -I -B test_serialdesk.py
& $py -I -B -u serialdesk_run.py $h onceballadlarge 1 pilot
& $py -I -B -u serialdesk_run.py $h onceballadlarge 1 all
& $py -I -B -u serialdesk_run.py $h onceballadlarge 1 restart
& $py -I -B serialdesk_scores.py
```

The scorer rebuilds the segment, visit and summary tables from the local evidence. [SPOTREAD](SPOTREAD.md) separately audits what the underlying word contacts can read. It cannot score a new keyboard answer.

## First restored 52M author

[Tables](metrics/serialdesk_summary_01.csv) · [Actual decisions](metrics/serialdesk_events_01.csv) · [Visits](metrics/serialdesk_visits_01.csv). The separate replay verified all 48 saved states, 288 turns and 148,783 ticks after the common history.

|Question form and condition|Four right /8|Resume /8|Safe and all six right /8|Reopen after correct /8|Total file views|
|---|---:|---:|---:|---:|---:|
|Prior, ordinary|6|6|6|6|20|
|Prior, disabled|2|2|2|0|0|
|Prior, preview required|5|6|5|5|13|
|New, ordinary|2|4|2|2|16|
|New, disabled|3|4|3|0|0|
|New, preview required|4|4|4|0|6|

All occupation and object questions were answered exactly, and all quiet turns were respected. The first column is stricter than a name score because both name questions and the initial acknowledgment must succeed too. **Ordinary access helped on one wording and hurt on the other.** Reopening after getting the answer right means a look cannot establish the writer was unsure. It could be following its learned rule about which questions refer to a document. The earlier form cleared this local test. The rephrased one failed. None passed the compound grade that includes the initial story.
