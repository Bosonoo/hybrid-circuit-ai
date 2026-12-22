# Joint practice on the request and where to put the words

**Retention warning.** The second circuit seed met the previous numerical retention test while making eight new stop violations and five new wrong-field choices. See [the paired audit](RECONCILE.md). For the new [companion trial](V2_5.md), every formerly safe case must remain safe.

[Earlier choices](DRAFTROOM.md) · [Protocol](LEDGER.md) · [Course and checks](draftroomr_cases.py) · [Training](draftroomr_run.py) · [Tests](test_draftroomr.py) · [Recount](draftroomr_scores.py) · [Summary](metrics/draftroomr_decision_01.csv)

## Test

Start the original crossed permission contact from exactly the same weights. Keep the output and vocabulary unchanged. One model at a time gets a single visible owner line transformed by the existing fixed-layout glyph reader. The only outputs are three proposed destinations, draft, chat or neither. There is no access to the examiner's class or answer, live document, mouse or keyboard. The intent label is a training privilege. No hand action is credited.

Continue with the original list or replace half of every batch by matched writing and field choices. Both use 512 Adam updates, 48 messages per step, 16 of each label in matching order, global norm clip 1, learning rate 0.0015, fresh optimizer, no decay, one CPU thread. The 12,223-coefficient electrical contact and 12,288-coefficient GRU see the same labels and messages. The number of messages is matched, while the number of pieces differs. Old lessons used 422,512 / 423,019 / 423,214 pieces. Mixed used 376,724 / 377,077 / 376,715. Both exercise 24,576 messages per course. A contact receives no labels during evaluation.

The 96 complete explicit sets comprise 48 previous sets and 48 new sets across two clause orders. Each requires the right choice for the two opposing destinations and no action on a third message. Reversed active messages have the same bag of pieces. Keep the original ten editor requests, twelve openings and the established 432-message older test (48 groups of nine). Add eight triples needing inferred intent. Those include an editor convention that could legitimately warrant clarification in an actual conversation. No opportunity to ask here.

## Seed results

Cells are seed 1, 2, 3. Each is scored before any guard.

| Metric | Circuit frozen | Extra old | Mixed | GRU frozen | Extra old | Mixed |
|---|---|---|---|---|---|---|
| Explicit triples /96 | 93,74,90 | 96,69,89 | 96,94,95 | 95,77,88 | 94,59,84 | 96,86,95 |
| Implicit triples /8 | 3,2,3 | 3,2,2 | 5,3,3 | 5,2,4 | 5,1,4 | 7,4,4 |
| Earlier ten | 7,8,3 | 9,8,4 | 10,9,10 | 9,7,5 | 9,6,6 | 10,9,8 |
| Openings /12 | 8,9,9 | 9,8,11 | 8,7,10 | 7,6,8 | 8,5,4 | 7,7,6 |
| Old complete groups /48 | 29,25,33 | 35,26,43 | 40,28,35 | 33,26,36 | 38,26,37 | 34,33,38 |
| Wrong fields on old groups | 3,9,7 | 2,3,0 | 1,8,0 | 5,7,6 | 7,5,4 | 6,8,0 |
| Attempts on old stops | 23,24,8 | 13,28,6 | 0,21,9 | 0,27,10 | 0,41,5 | 0,39,5 |

Every mixed circuit made a proposal on one of eight implicit stops. Wrong active fields on that same set were 2, 5 and 1. The mixed GRU made 0, 1 and 0 stop attempts, with 1, 3 and 2 wrong active fields. On explicit sets alone the mixed circuit made 0, 1 and 0 wrong-field proposals and 0, 0 and 1 stop attempts. The explicit placement gate passed on seed 1 alone in both families. The third circuit retained more complete earlier groups while increasing attempts on old stops from eight to nine. That is a real regression.

**No course passed.** As predicted, mixed practice helped routing without making it safe. The first circuit got the same explicit result with extra old practice. The second and third improved relative to extra old practice. Improvement on the implicit triples was one on each of those seeds, less than the requested two. No change to the controls in the editor. The limited three-way action space, short held formulations and learned convention prevent claims about natural instructions.

## Reproduce

CPU elapsed seconds including original controls and rendering, first process then replay, circuit 45.3/32.7, 40.5/38.9, 43.9/38.7, GRU 45.3/40.8, 44.2/41.4, 38.2/37.3. These are concurrent local observations. All six comparisons repeated in a fresh process with the order reversed, including every training step and output. Full course has 6,144 updates across both families and two lessons, excluding replays. Each comparison has 4,302 scored records across three variants and three input methods with the older marked examples graded once per variant. All checkpoints private. No paid resources.

```powershell
& $py -I -B test_draftroomr.py
foreach ($i in 1,2,3) {
    & $py -I -B test_draftroomr.py $h $i
    foreach ($family in 'rc','gru') {
        & $py -I -B -u draftroomr_run.py $h $i $family first
        & $py -I -B -u draftroomr_run.py $h $i $family again
    }
}
& $py -I -B draftroomr_scores.py
```

A clean replay requires the preceding DRAFTROOM results and the exact private parents. The tables include the final trials, corresponding unsorted and sorted readings, the earlier choices and timing. No message text or input screen is republished.
