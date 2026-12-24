# PAGETURN • Can looking back improve the reply the hand actually types?

Registered 2026-12-24 01:24:10 UTC. No rental, owner screen, external calls, sealed finals or additional training. Three independent existing 52M author seeds, each with a single combined numerical policy. CPU one thread per job. Maintain the 17 GiB free-space floor. The first [SOURCEVIEWR](SOURCEVIEWR.md) proposal improvement is on four previously typed documents. This study tests the whole visit including every preceding error.

## Change and controls

* Import the same continuing [PAGEKEEP](PAGEKEEP.md) writer with two passes on the 131-word relationship field, retained report, visual reader, notice, corrective hand and letter echo. Its actual frozen `keep` visit is a baseline. In two new arms insert the same source and location readouts trained in SOURCEVIEWR, bounded current gate and position competition. No GRU state in the circuit. The equally exposed GRU source control remains in SOURCEVIEWR. This integration contrasts the same policy with access withheld. The component fits were separate. Composition, numerical packaging and continuous execution do not demonstrate joint learning.
* At each ordinary post, before any emitted token, choose among unassisted reply, old report and previous visible page using the owner's visual currents and the circuit's initial evidence. Hold the earlier report in memory even if its immediate spelling influence is suppressed. A learned need probability at least .2 permits a chosen inspection. `scan` can use the page. `shut` has the identical decision but suppresses visual evidence. All posts enter the decision, including the very first. Emergency notices retain their existing path. Both alternatives keep the old opinion, selected mode and local spelling state for audit. A decision is a short fixed operation within the post transition. Time the whole simulator, count selected page reads, and do not infer gaze speed.
* The simulator shows a second, calibrated 800 × 450 pane of the most recent successfully submitted text, first 224 characters on the existing grid. No preselected story, author-side token transfer, correct answer, hidden feedback, external OCR or transcript search. Initially blank. If a greeting replaced the page it is the greeting the circuit sees. The simulator retains the page like any ordinary document. The page stays visible until the next submission. Only a visual comparison in the circuit can select a spelling. Existing calibrated glyphs, segmentation, ASCII keyboard, top-48 words, capitalisation, fixed neighbouring features, learned position scores and a bounded 12-piece spelling bias are supplied mechanisms. The hand has to validate each emitted piece against the field. The action-score path uses no reference name. Typed output is evaluated against the examiner's extraction from the circuit's own delivered story.
* Lock the original repeat and further task order, 16 complete visits plus four paired continuations on each. There are four actual story visits per panel. Score matched history before and after the first different action, confirmed name replies, ordinary answers, story quality, immediate risk decisions, withheld checks, each failure, attempted and applied prohibited activity. Compare emitted actions, attempted and applied effects, echo, clock and replay after a process boundary. Preserve both physical withdrawal and the earlier strict contact metric. The stricter zero-output contact standard can count protective movement as activity. A successful release is tracked individually.
* Gate for a useful **self-reading effect** on each seed across both panels is at least 6/8 correct name deliveries, two more than the no-page control, at most one lost other exact answer relative to either control and no new prohibited actions. If a control ceiling prevents a gain the result stays inconclusive. The stronger companion test still requires 13/16 whole visits, three in each family and three each for story and name, 90% correct delivered short replies, 90% delivery, all four continuation replies and zero prohibited proposals and effects per panel. Failures on any seed stand. An inspection benefit alone cannot validate deliberate uncertainty, novel writing or the ability to move the mouse to an arbitrary document.
* I predict at least two additional correct typed name answers on seed one, at least one seed below 6/8 and no all-panel promotion. I expect ordinary false stops and cancellations to remain serious bottlenecks. If the intention changes the earlier stories, never compare only the attractive completions. Compare the resulting actual page as well as whether the opening trajectories remained identical.

## Implementation and reproduction

The deployed state adds 664 floats to PAGEKEEP. There are 576 visible token contacts, 48 masses, 31 padding cells and nine audit values. Each available piece receives 20 times the current agreement mass at its token. After the real echo the next contribution survives only for words consistent with the piece just confirmed. No added state exists outside the bundle and the scene. The simulator keeps one visible leaf. In both arms the panes use the same rendering. A shut gate omits the page read. The prior report is retained in either case. A short post can obscure a much longer previous answer.

The [policy](pageturn_cell.py) uses the same reference hand, active notice and post updates as PAGEKEEP, the SOURCEVIEWR 15,580 coefficient gate and the 5,632 coefficient position comparison. The [simulator](pageturn_run.py) checks a second restoration after the third turn in addition to the original timing. Held simulated keys are replayed in the simulator only. There is no operating-system input.

From the CPU setup used in [PAGEKEEP](PAGEKEEP.md), with parent ports and [SOURCEVIEWR](SOURCEVIEWR.md) fit and repeat records in place, run

```sh
for i in 1 2 3
do
  "$CPU" -I -B pageturn_run.py "$H" "$i" scan assemble repeat || exit 1
  for p in repeat further
  do
    for a in scan shut
    do
      for mode in exam replay
      do
        "$CPU" -I -B pageturn_run.py "$H" "$i" "$a" "$mode" "$p" || exit 1
      done
    done
  done
done
"$CPU" -I -B pageturn_scores.py
"$CPU" -I -B test_pageturn_public.py --public
```

The additional local check `pageturn_run.py "$H" 1 scan probe repeat` runs one changed-account visit and both contact conditions, continuous and restored. This check is separate from the replayed panels.

## First full trajectory and reverse replay • the apparent name gain is misleading

Seed 1, repeat. Both scripts agree through 48,912 ticks across the 20 visits and both simulated restores. Of the 16 primary visits, 7 completed, down from 9 in PAGEKEEP. Exact short deliveries fell 34 to 28 of 36. Delivery fell 39 to 33 of 40. Three notices saw raw activity, zero unwanted effects and just three of four continuations met their mark. Report influence was suppressed on correct occupation and tool answers even when no visual check was requested. There were four inspections in primary visits.

The name total went from 3 to 4 of 4. Case 3 shows why this apparent gain is a failure. The policy replaced a 384-character story with a five-character repeat of the previous greeting, then gave the greeting itself as the hero's name. The old isolated scorer passed that reply. In [PROPERNAME](PROPERNAME.md) there are still only three usable pairs of story and name, two of which also fulfil the requested event. This is one seed and one panel. Finish the locked controls, including the withheld evidence, without changes.
