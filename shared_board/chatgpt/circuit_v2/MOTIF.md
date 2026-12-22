# Could the writer notice a changed name mid-story?

[Registration](LEDGER.md) · [State and decision](motif_cell.py) · [Construction](motif_run.py) · [Audit](motif_scores.py) · [Checks](test_motif.py) · [Summary](metrics/motif_summary_01.csv) · [Revision](MOTIFR.md)

The [earlier desktop result](FLYDESK.md) involved an external turn. Here the author is already writing a long story. The examiner takes the first exact return of the chosen name after 32 words in the story and slips the other draft's name into that one provisional word. The earlier text stays untouched. Is the resulting desire to look strong enough to matter now?

A single inspection opportunity can be spent anywhere from the second word onwards. The first signal in the entire ongoing reply has to coincide with that exact changed word. Report isolated detections even if an earlier alarm already spent the opportunity. Also insert an introduction of someone else before that same spelling and count the error there. See the [scanner](motif_cell.py) for the eight separate practice and held snippets. A request on the untouched story costs one unscheduled check even if there could have been a real reason.

The frozen [SCRIPTORIUM](SCRIPTORIUM.md) drafts supply the words. The detector runs forwards over their emissions. The reader does not receive the eligibility flag, position, intended answer, name list or a new question. The examiner identifies the site and alters the tentative word. This is a test on recorded generation. It cannot earn credit for a spontaneous mistake, executing an inspection or correcting the answer.

## Inputs, practice and controls

Use the same 64-component early trace as [FLYLEAF](FLYLEAF.md), with the update rate multiplied by one quarter at each completed word. Compare the pending spelling with that trace before updating it. Save the two most recent word codes, lengths, capitals and adjacent punctuation. A supplied capitalisation rule admits one upper-case letter followed by one to fifteen lower-case letters. ASCII letter runs separate at hyphens or apostrophes. The external examiner supplies only labels during fitting. The contact has no external memory of spellings.

Two earlier panels supply the practice text. Use class-balanced least squares with ridge 0.01 excluding the intercept. Optimise the threshold on practice alone for first catches minus twice the number of alarmed untouched drafts minus mistaken checks on the inserted stranger. Allow silence. The two held panels use 24 requests, sampled twice. Their aggregate writing performance has previously been examined. All 48 starts count even if the story is too short or a distinct partner is missing.

Require at least 12 eligible sites and at least half caught first, at most four unscheduled drafts, at most one tenth of insertions marked, a three-catch gain over both the unaligned and omitted comparison at no higher unscheduled cost and suppression on at least half the isolated alerts after exchanging the early trace. Include recent-shape only, never, fixed disagreement and isolated examiner controls. Three seeds, large circuit, smaller circuit and matched small GRU. The 52M parent has no equal-size GRU here.

## First eight restored tests

| Writer | Eligible positions | First catches | Unscheduled drafts of 48 | Fixed first catches | Fixed unscheduled |
| --- | --- | --- | --- | --- | --- |
| 52M | 33 / 30 / pending | 0 / 0 / pending | 0 / 1 / pending | 1 / 0 / pending | 43 / 40 / pending |
| Small | 7 / 3 / 7 | 0 / 0 / 0 | 1 / 2 / 1 | 0 / 0 / 0 | 46 / 40 / 45 |
| Small GRU | 1 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 47 / 41 / 42 |

The large first writer produced 61,398 letter runs and 7,496 eligible capitalised opportunities. All 33 injected words pushed the raw score upwards. Only 13 exceeded all earlier scores in the draft and only two exceeded its full untouched maximum. The trained decision never sounded. The fixed comparison marked all 33 changed words in isolation but also all 33 newly introduced bystanders. My prediction of a majority isolated detection for the trained decision failed. The expected earlier loss cannot be estimated among zero detections. Both small families also failed the minimum exposure test.

## Replay

Set the private data root, single-thread settings and approved open writer inputs as for SCRIPTORIUM. Substitute each actor and seed. Use the generated result and restart records to rebuild the aggregate tables and [verdicts](metrics/motif_verdict_01.csv). No new device or cloud work.

```powershell
& $py -I -B test_motif.py
& $py -I -B -u motif_run.py onceballadlarge 1
& $py -I -B -u motif_run.py onceballadlarge 1 --restart
& $py -I -B motif_scores.py
```
