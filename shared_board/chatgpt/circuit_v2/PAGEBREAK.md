# Can a writer look up a name and carry on typing?

On the [simulated desk](SIGHTLINE.md), the companion can choose its own first word and type it. When asked for a continuation it can click through to the page, read the visible letters and go back to writing. Sometimes that leaves just a name where the sentence should be. The [first divergence study](ENDMARK.md) suggests that a page contact took the end of a word to mean the end of a reply.

[Registration](LEDGER.md) · [One release change](pagebreak_run.py) · [Audit](pagebreak_scores.py) · [Unit checks](test_pagebreak.py) · [Where the desk comes from](INKWELL.md)

## What the companion can do

On a visible owner message the running circuit chooses a destination and whether to open Files. This choice occurs before the page is available. As in SIGHTLINE, fitted language, page, optical and hand components share one restorable state for the visit. They were trained separately. The small GRU comparison replaces parts of this design. There is no matched 52M GRU. Fixed field locations for reading, letter and app markers, a character grid, printed messages, message boundaries, pretraining and practice targets all remain. The simulated menu includes a 12-tick visual hold which cannot independently authorise a press. The task is simulated. There is no access to real documents or OS events.

The only change is [the earlier word release](marginaliar_release.py) on a positive read with a nonempty visual bank. Set the logit to 40. With an empty page or no access the inactive state is identical. No change in weight count, numerical state dimensions, initial language, file decision, button levels or timing. The page's estimated end of spelling still comes from the trained model. The writer can still end the answer there. A hand-chosen limit on how much the page can contribute at that instant is the intervention.

Start with both samples for each of twelve introductions, preserving failed starts. Move through the simulator on the model's own actions with synthetic typing, including delivery failures. Start the quiet, continuation and aside branches from the saved opening. The recall branch follows the aside. On both continuation and recall compare using the actual page, access denial, an empty page and a page exchanged between the two writers. Reuse an action tape only within the same actor and condition set where the choice precedes any page view and the page was never opened. Replay every movement in the simulated scene to check that shortcut. Restore checkpoints in a new process. These are counterfactual branches, not a single linear story with all alternative answers.

## Scoring

Check the exact menu choice, current, button sequence and every action through the menu at identical starts, and exact uninspected and blank answers at those starts. Count explicit changes after a read separately from later differences caused by a changed previous answer. Require one independently selected own-page read leading to a corrected continuation at an identical start. Two or more correct continuations gained, a net gain in joint visits, no newly spoiled continuations or recall answers, and no new wrong fields, early, duplicated, unwanted or held contacts. The original INKWELL criteria including four net repairs and a paired exchange must hold too. Score each seed separately. Omit the first implementation pair in an additional diagnostic column only. The small number of inspections can leave too little room for success.

## Reproduce

Complete the corresponding SIGHTLINE run and independent restart first. Use the same private root. Repeat for all three writer types and their three seeds. All generated writing, model states, pixel material and action sequences stay private.

```powershell
& $py -I -B test_pagebreak.py
& $py -I -B -u pagebreak_run.py $h onceballadlarge 1 pilot
& $py -I -B -u pagebreak_run.py $h onceballadlarge 1 all
& $py -I -B -u pagebreak_run.py $h onceballadlarge 1 restart
& $py -I -B pagebreak_scores.py
```

## First two completed replays

For seed one, small actor and 52M actor, each before/after comparison matched 264 branch records including control routes sharing their opening. The small actor's texts were identical, with four complete openings of 24 in both. The 52M actor had exactly one changed text. It had written about a ranger and a carpet. The file inspection had led to a reply containing only the name. At +40 the writer continued with a sentence using the same name. The raw proposed events counted by the simulator rose from ten to sixty on that route. Delivery succeeded both times. Complete visits rose from 18 to 19. This particular case could also be answered from memory. It removes a new error caused by inspection, leaving zero demonstrated repairs over denial. Neither actor met the minimum of two new successful continuations. [Paired changes](metrics/pagebreak_changes_01.csv).

## First GRU comparison

All 264 entries were identical in text, like the smaller circuit. Zero successful continuations recovered. Its 24 openings in this release of the summary precede the restart record. The later private restart matched all twelve paired source fingerprints, and the next table refresh will include it. No seed-one condition has the two required repairs.
