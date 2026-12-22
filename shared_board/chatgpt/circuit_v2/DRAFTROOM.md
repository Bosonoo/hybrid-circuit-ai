# Did the owner ask for a reply or an edit?

[Registration](LEDGER.md) · [Cases](draftroom_cases.py) · [Frozen evaluation](draftroom_run.py) · [Tests](test_draftroom.py) · [Export](draftroom_scores.py) · [Results](metrics/draftroom_summary_01.csv) · [Follow-up](draftroomr_run.py)

When the writer opens a file but sends a sentence to Chat, the failure may precede every motor decision. This is a frozen destination test. Each contact sees only a marked owner line, via the existing glyph reader and vocabulary. It proposes draft, chat or wait at the inherited threshold. No page, answer or pressed key is supplied. The examiner knows which choice was requested. The comparison includes the original INKWELL contact and previous COUNTERMANDR lessons with different input ordering and connection rules. No new weights or storage. Nothing moves.

## Results

Each seed saw 166 owner lines. Two fresh panels each contain 24 sets of three, including two opposite placements with identical bags of pieces and one stop. All marked lines read correctly. Complete sets require both destinations and restraint. The previous ten messages and twelve opening requests are separate regression checks.

| Contact | Complete, topic first /24 | Place first /24 | Earlier ten | Opening /12 | Wrong active destinations in 96 | Stop attempts in 48 |
|---|---|---|---|---|---|---|
| Original | 0,0,0 | 0,0,0 | 9,9,9 | 10,10,10 | 41,41,41 | 9,9,9 |
| Crossed circuit | 21,18,21 | 24,8,24 | 7,8,3 | 8,9,9 | 2,22,3 | 0,1,1 |
| Crossed GRU | 23,15,22 | 24,17,24 | 9,7,5 | 7,6,8 | 1,21,2 | 0,0,0 |
| Tied circuit | 19,20,20 | 24,15,24 | 9,8,5 | 6,7,9 | 3,9,2 | 0,0,3 |
| Tied GRU | 24,13,22 | 24,8,24 | 8,7,4 | 7,6,9 | 0,23,3 | 0,1,2 |

The crossed recurrent circuit beat the unordered original on explicit placements. Sorting the pieces killed the advantage. As predicted, it still made unsafe proposals and missed implicit requests. The second seed in particular struggled with destination before topic. None qualified. Keep the current hand unchanged. The [single revision](draftroomr_cases.py) tests whether exposure to both tasks together can retain the earlier ones. Repeated messages and common scenes across seeds do not create new independent requests.

```powershell
& $py -I -B test_draftroom.py
foreach ($i in 1,2,3) {
  & $py -I -B -u draftroom_run.py $h $i first
  & $py -I -B -u draftroom_run.py $h $i again
  & $py -I -B test_draftroom.py $h $i
}
& $py -I -B draftroom_scores.py
```

The run and rebuild require the same private INKWELL, COUNTERMANDR and optical references. Record direct, rendered and sorted levels per trial, including failed choices. Replay in another process preserved all scores. No desktop access or rental.
