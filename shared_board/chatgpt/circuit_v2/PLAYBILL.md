# Which changes the answer more, the sentence or the question?

[LIMELIGHT](LIMELIGHT.md) changed a display and a question together. To separate them, take the same frozen contact, the same 48 pairs per set and every combination of practice and held wording for each question. The same signed page deposit receives each question independently. Four tasks, two sides, 24 practiced and 12 held variants each, three overlapping sets, six views of the contact. This makes 248,832 internal readings per writer. Keep the page pair as the unit. A single layout appears several times. None of these uses a motor, emits a story, or selects among supplied answers.

[Register](LEDGER.md) · [Measurements](playbill_run.py) · [Checks](test_playbill.py) · [Recount](playbill_scores.py) · [Effect estimates](metrics/playbill_decision_01.csv) · [Per-role measures](metrics/playbill_summary_01.csv)

A raw spelling has to win through its stop, ties fail. Also measure which row has uniquely highest evidence. A complete pair needs the name, place, object and final word on both sides. The four questions use the same variant number when counting a complete pair. Mean counts average over variants. The grid stores bit 0 through 23 for practice and 24 through 35 for new questions. Check each original assignment against its old score before accepting the grid. Require a change of eight pairs and twice the other positive effect on every seed before assigning a dominant cause.

## First 52M writer

| Page frames | Practice question mean out of 48 | Held question mean out of 48 |
|---|---:|---:|
| Familiar | 48 | 36.5 |
| Changed | 19.375 | 17.25 |

For the on-time contact, the average cost of changing the sentence frame was 23.9375 pairs and changing the question cost 6.8125. Four changed pairs always succeeded under held wording, 20 always failed, 24 varied. My prediction that at least 32 pairs would be stable missed. The higher frame cost does not make wording safe. Looking back at a place question on the same familiar displays gave 96 correct of 96 for one wording and 27 for another. Do not use a chosen wording as a score. This is one writer and the full grid repeated after restart.

```powershell
& $py -I -B test_playbill.py
& $py -I -B -u playbill_run.py $h onceballadlarge 1 open
& $py -I -B -u playbill_run.py $h onceballadlarge 1 open --restart
& $py -I -B playbill_scores.py
```
