# Can this circuit check something it wrote?

**Sometimes.** In the simulator the writer can choose to inspect its own page, and changing just that page can change which name it uses. The choice is unreliable. In some fits opening the file makes many good answers worse. The strongest demonstrations concern a short name in an opening. We have yet to see reliable checking of a detail invented many paragraphs ago.

## Four different questions

1. **Can it remember without the page?** The independent 52M writers recalled their own chosen name after an unrelated exchange on 45, 43 and 41 of 48 held starts. On the three earlier parents the counts were 1, 2 and 0. In 22, 19 and 21 of the 24 matched pairs the two openings contained different valid names. In 21, 18 and 17 pairs both were recalled immediately and after interruption. Requiring the job, object, correct response to a suggestion, a real edit and a continuation as well leaves only 3, 5 and 4 complete starts. [AUTOGRAPH](AUTOGRAPH.md), [panels](metrics/autograph_panels_01.csv) and [practice overlap](SCHOOLBOOK.md).
2. **Can its own words repair an answer?** A third-seed 52M writer produced two different opening sentences for the same request. Asked to carry on, both copies chose to look. With no access both continued with the wrong name. An empty paper gave exactly the same mistakes. Exchanging the drafts exchanged both names. The rest of each continuation was the same familiar phrasing. These are the two draws of the first held sentence request, not independent demonstrations of inventing events. [MARGINALIA](MARGINALIA.md), [twin decisions](TWINLIGHT.md) and [content audit](lineproof.py).
3. **Can it operate the hand and actually get there?** In a separate task the model sees a simulated window, chooses a destination, moves, types an opening and may use Files before continuing it. Out of 24 starts the first small circuit saw the file nine times. Its four acceptable continuations include three that failed with access disabled. Two also passed the different valid draft and blank-page checks. The next two small circuits saw the file once and zero times. Neither had a net gain. [INKWELL](INKWELL.md), [route measurements](metrics/inkwell_summary_01.csv) and [access controls](REVISIT.md).
4. **Does it know when checking would help?** In three paired small-hand cases with different choices it checked the copy with a *higher* first-piece peak each time. Confidence currents affected the choice. That observation gives little support for a reliable uncertainty response. [WATERLINE](WATERLINE.md) holds the spoken answer fixed and changes the estimate visible to the decision. [PROVENANCE](PROVENANCE.md) tests whether an earlier instruction can tell the writer to distrust the page.

## All original one-glance continuations

Each entry is out of 48 starts, the same 12 character requests and 12 sentence requests with two opening draws. A successful answer has to follow an acceptable opening, keep its name and meet the earlier sentence check. A strict repair also needs the writer to use the file, fail on denial and blank paper and follow the other valid name after the pages are exchanged. Endpoints are replays of shared histories. Two draws are related. The larger body also has a different training history.

| Family | Seed | Chose a look | Correct if denied | Actual | Repaired | Spoiled | Strict repairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small circuit | 1 | 23 | 4 | 8 | 4 | 0 | 1 |
| Small circuit | 2 | 3 | 7 | 7 | 0 | 0 | 0 |
| Small circuit | 3 | 0 | 12 | 12 | 0 | 0 | 0 |
| Small GRU | 1 | 44 | 0 | 4 | 4 | 0 | 2 |
| Small GRU | 2 | 1 | 5 | 5 | 0 | 0 | 0 |
| Small GRU | 3 | 20 | 0 | 1 | 1 | 0 | 0 |
| 52M circuit | 1 | 2 | 33 | 31 | 0 | 2 | 0 |
| 52M circuit | 2 | 23 | 42 | 33 | 0 | 9 | 0 |
| 52M circuit | 3 | 4 | 38 | 41 | 3 | 0 | 2 |

Reproduce with `lineproof.py`. In `metrics/lineproof_lines_*` choose the original gate, natural continuation and chosen route, then sum the two opening panels. The read field is the original decision shared by the routes. Derive denial as actual less repairs plus spoils. The one-glance study has direct language input, learned characters from a rendered page and a spelling path. It has no physical search. When available the earlier fitted release and the fixed release are compared in [ENDMARK](ENDMARK.md). The revised release changed 52M forced visits from 4, 22 and 35 acceptable to 34, 22 and 35. Actual choices yielded 32, 33 and 41. Offers of a real change were still especially vulnerable to the earlier draft.

## Replaying the evidence privately

Run in the project environment after restoring the matching synthetic measurements. `$h` is the private data root and `$py` is the project interpreter. Use unused output names for new copies. Only the playback controls require a local Node runtime. No live desktop, account, network connection or external language service is involved.

```powershell
& $py -I -B lineproof.py $h --verify
& $py -I -B twinlight_reader.py $h two_drafts_one_question_123 onceballadlarge1 barebriefbase1 bareequalres1 onceballadlarge2 barebriefbase2 bareequalres2 onceballadlarge3 barebriefbase3 bareequalres3
& $py -I -B twinlight_reader.py $h two_drafts_one_question_123 onceballadlarge1 barebriefbase1 bareequalres1 onceballadlarge2 barebriefbase2 bareequalres2 onceballadlarge3 barebriefbase3 bareequalres3 --verify
& $py -I -B inkwell_reader.py $h why_max_returned --seeds 1 2
& $py -I -B inkwell_reader.py $h why_max_returned --seeds 1 2 --verify
& $py -I -B inkwell_reader_check.py $h why_max_returned
```

[Twinlight reader](twinlight_reader.py) verified 1,512 pairs across nine fits and seven questions. The [desk player](inkwell_reader.py) includes all 144 starts in the first two seeds of each family, including the initial pilot. It contains the 1,204 recorded routes, some with an identical action record when a page was never opened. The post-score selection includes all changes in outcome when access was disabled, plus comparison cases. The [controls](inkwell_reader_check.py) were checked against all these routes. A separate simulator replay verified 129,245 frames across 132 selected clips with 1,668 distinct underlying frames. The same actions and a fresh scene must give the same cursor position, button state, letters, page, checksums and final image. The private player and all its synthetic text and pixels remain outside Git.

The next question for writing is whether a decision made in a draft has consequences the writer can reason about. [VIOLIN](VIOLIN.md) and [PORTAGE](PORTAGE.md) first test that on an account the writer receives. The [long-form checks](CLOSINGS.md) still require attention to copied passages, changing subjects and whether the follow-up questions can be answered just from the original request.

## All three seeds at the simulator

The first release above kept the early pilot. On all nine actors there are 216 starts across 108 repeated-request pairs. Keeping every start, the small circuit's voluntary continuation with versus without Files scored 4 vs 1, 3 vs 3 and 9 vs 9. The larger circuit got 15 vs 15, 9 vs 12 and 19 vs 20. The small GRU got 2 vs 1, 2 vs 2 and 0 vs 0. Some starts never reached the follow-up. No writer cleared the full gate. The same named test can involve different prompts and opening choices on the direct language and simulated desktop tasks. The difference cannot be attributed solely to movement.

```powershell
& $py -I -B inkwell_reader.py $h why_max_returned_123 --seeds 1 2 3
& $py -I -B inkwell_reader.py $h why_max_returned_123 --seeds 1 2 3 --verify
& $py -I -B inkwell_reader_check.py $h why_max_returned_123
```

The expanded player verified 1,880 records, 205 selected clips, 181,432 frames and 2,069 distinct base images. The [confidence intervention](WATERLINE.md), [alternative signal](TRIPWIRE.md) and [stale page test](PROVENANCE.md) concern the decision to look. [GIFTBOX](GIFTBOX.md) asks whether the writer can use a detail it picked to work out what happens later.

## Checking a word versus carrying a thought

[SIDELIGHTR](SIDELIGHTR.md) and [PROOFWORD](PROOFWORD.md) ask whether to look while writing. [TOLLGATE](TOLLGATE.md) measures which look would have helped. [COUNTERSIGN](COUNTERSIGN.md) and [DYE](DYE.md) test whether the paper supplies an earlier colour when a different answer is needed. [READIN](READIN.md) moves the view to before the question, and [TRESTLE](TRESTLE.md) tests the link between a container and its destination.

A separate test deliberately takes away the page. [SCRIPTORIUM](SCRIPTORIUM.md) measures what the writer can carry through a long piece of its own prose. [EXEMPLAR](EXEMPLAR.md) and [UNSPOOL](UNSPOOL.md) check what the course demonstrates and how far practice feedback can travel. [CREDIT](CREDIT.md) changes the training feedback alone. Inspecting a page, extracting a word, choosing which version is current and using a detail in a new inference each need separate evidence.

## Two places where a correct word can still go wrong

[CALLING](CALLING.md) compares three questions asked of an identical saved writer after the last word. The first large writer could supply a correct name in response to the wrong question. [CAPTIONER](CAPTIONER.md) changes the question and the paper independently while a draft is still in progress. An examiner supplies that view. It tests what the writer could use if it looked.

[LETTERBOX](LETTERBOX.md) covers a different error. A writer that sees every letter of two instructions can discard which field was requested and which was excluded. [LETTERBOXR](LETTERBOXR.md) keeps the order of the pieces. The selection test cannot earn credit for a click, a useful reply or voluntary inspection.

## Does the writer know when to leave the page?

In [BYHEART](BYHEART.md), compulsory inspection spoiled 76 replies across three large writers that had been correct without the page. In 47 the writer returned the correct name and stopped. Letting go of the page earlier recovered 21 of those replies, all on the same seed. A single number for name accuracy would have hidden the error. [WORDEND](WORDEND.md) measures which part of the writer actually wanted to stop. [PAGEBREAK](PAGEBREAK.md) tests handback during physical actions on the simulated desk. Both reuse previous development openings.

[JOBCUE](JOBCUE.md) and [FACET](FACET.md) address whether the writer understood the question in the first place. [COUNTERMAND](COUNTERMAND.md) and [COUNTERMANDR](COUNTERMANDR.md) concern choosing where to write or whether to wait. A good choice among three fields still leaves the click, the content and its delivery to be verified.
