# Is a second look worth the time?

When shown the first sentence, the first [FRONTISPIECE](FRONTISPIECE.md) writer could often supply its final word. It rarely reopened the document for that question. Try changing only its decision to look. Keep the wording, page, visual field, spelling contacts, actual drafts and frozen writer identical. This is a test on an owner question. It does not test spontaneous corrections during composition.

[Register](LEDGER.md) · [State and rule](placemark_cell.py) · [Practice and replay](placemark_run.py) · [Judgement](placemark_measure.py) · [Unit tests](test_placemark.py) · [Public data builder](placemark_scores.py)

## What information exists before looking?

* Reconstruct a bounded state from the actual emitted characters. As each run of letters arrives, rotate the accumulating 16 signs by one and multiply by the next letter's fixed signs. Keep the first completed run and the run preceding the first terminal mark. Two signs of length 16, a running sign and four indicators cost 52 values. This positional bias is supplied. A 16-value collision is possible. The test replays emissions to recover the state. Deployment would require updating the trace during composition.
* Preview the frozen writer's own answer privately for up to twelve pieces. Compare its first word from at most 16 characters to the two stored contacts. Combine the two cosines with the 32 learnt question currents, their 64 pairwise products and a bias. The head has 99 coefficients. An individual choice uses no image or examiner labels. A positive drive asks to see the page.
* Fit by ridge regression with column standardisation and penalty ten. Practice supplies the value of a look, one point for a repaired error, minus one for a spoiled answer and zero otherwise, minus 0.1 per visit. Score both branches only in practice. Keep unanswerable starts. Two panels, two author samples, 12 requests and four tasks give 192 practice labels. They share the same writer and task families with the two evaluation panels. Alternate phrasings are held back.
* Compare topic only, agreement only, shuffled practice agreements, reversed positions, a different author's trace from the same request, both traces blank, the earlier policy, a fixed threshold, always and never. The separate hindsight maximum is a bound. Replay every live delivery and check it against the matched previously recorded branch. Score the other decisions using those branches. The final score includes every attempted start.

A useful opportunity on identical questions has one draft where a look repairs the answer and one where it does nothing or harms it. Count looking on only the helpful side and only the harmful or neutral side separately. A pair where neither can improve is outside this opportunity count but still pays for any visit and records any spoil. Require at least four useful pairs, choosing the right side alone in half, with two more good than bad choices. Require a net four-point lead over the previous and constant policies and two over topic only and shuffled. Require four additional ending repairs, at most one additional spoil each for names and items, then check the separate detail gates. Test three seeds per writer. A larger raw answer count alone cannot establish good judgement.

The first preflight detected a width assertion inherited from a 64-value experiment. The 16-value recurrence was implemented directly before fitting. No scores from a failed fit were used.

```powershell
& $py -I -B test_placemark.py
& $py -I -B -u placemark_run.py $h onceballadlarge 1 open
& $py -I -B -u placemark_run.py $h onceballadlarge 1 open --restart
& $py -I -B placemark_scores.py
```

## First 52M comparison, restored

The joint contact asked 49 times on 192 branches. Eleven misses were repaired with no prior correct reply harmed, taking 22 right to 33. The earlier contact got 29. A question-only decision gave 53 replies with 124 checks. Always checking gave 62 and spoiled ten previous successes. Net scores were 28.1 for the joint contact, 40.6 for question alone, 42.8 for always and 32.7 for shuffled agreement lessons. The best choice with the benefit already known would score 67. This last choice cannot be used by the actor.

There were 26 same-question opportunities. Only one got a check on the more useful draft alone, none on just the less useful draft. The remaining 25 got the same choice for both. In ten opportunities one draft had no eligible target. Only one paired a repair with a spoil. Swapping the positional signs changed 11 decisions. The full policy got three final words, far short of my forecast above twelve. The topic-only control got 24. [The revision](PLACEMARKR.md) tests whether suppressing weak matches before forming products helps.
