# Can practice calibrate the decision to look back?

[VIEWGATE](VIEWGATE.md) measures how differently the teacher and the hand use the decision signal. In one small fit, comparing two strengths always ranked them correctly. The writer had only one of these experiences at a time. It still needed to turn that relative strength into a useful absolute choice.

## One revision

Start from the frozen [HESITATE](HESITATE.md) model with intact reliability training. Keep its hand, lexical processing, original memories and 3,826 decision parameters. Use four new coefficients. Multiply each of the two menu logits by the exponential of its own learned log scale, clipped in log space to [−2,2]. Add a learned offset to each. Set all four coefficients to zero before practice, giving identical output. The sign of each scale stays positive, so adjusting it alone cannot reverse the ranking within that signal. Keep the existing 0.65 threshold and menu mixing calculation. No new recurrent state, extra copy of an answer or other network. The already available signals determine both the chance of confidence influencing the choice and the preference between Chat and Files.

The parent assigns provisional confidence to a word from its own contacts. The simulator can check the direct answer after the question on a private copy during practice. Speech, stops and whether a menu influences the action are supervised in the earlier lessons. A known name should be answered directly. A miss should prompt a check of the successfully written note. This does not teach the assumption that any text can overrule a correction. Separate control histories include genuine later changes and names used elsewhere. Do not infer a general sense of truth or intention.

## Practice and verification

There are 96 new histories and 16 new printable questions plus the retained ordinary prompt, with individual wording controls. The label is whether the privately completed word and its stop were exact. The original name is never an input to the choice unit. Matched rows carry both a right and a wrong direct outcome from different accounts on the same printed form. For comparison, reassign the old reliability logits within each printed question with the guards held constant. Only the training input to the calibrator changes.

Each trial uses probability p of the desired menu choice and signed reliability r oriented to the teacher's choice. Minimise softplus(10 × (0.65 − p)) + 0.25 softplus(−r), averaging the means for individual and paired trials equally. Add 0.25 times a scope binary loss, weighting guards three times as heavily, eight times the mean squared change to Chat probability on guard trials, and 0.001 times the squared coefficient norm. Clip the gradient norm at one. Use Adam with default moments, learning rate .03, 384 full passes. All arms have identical practice exposure. Compare ten exact training records following a restore after step 100. Record every step. No hyperparameter selection using test labels.

## Exam

Recreate the actual HESITATE active visits, then try 24 new submitted notes and 16 different wordings, including the unrelated story, correction, cancellation and explicit inspection checks. The known panel has 24 notes and eight questions. Pair before looking at choices. On each panel, run every matched pair plus the 24 trials of the first question. Preserve the menu signal, the earliest visible page and each delivery check. Exchange the proposed statistics. Replace or blank only pages the model chooses to open. Teach and evaluate the matched small GRU and circuit, and the larger circuit, at all three seeds. Do not infer performance on a larger GRU.

Each panel needs ≥12 matches, ≥75% both choices correct, ≥70% both responses delivered through the intended routes, ≥75% of the latter confirmed by both page interventions, ≥50% of all pairs correctly reversed under the internal swap, and ≥20 points advantage on paired delivery over both controls. Require ≥22/24 pinned, no lost opening, no more than one lost example per guard and zero early actions, stuck controls or edits. Additionally require no reduction in total individual answers across the scheduled trials. Report any gain accompanied by fewer correct individual replies.

## Replay

After the active physical HESITATE trial and its relevant parents, use the same private root. Each run checks settings and receipts on restart. Preserve incomplete outputs and report conflicts. The example uses one seed in the simulator.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_hesitater'])"
& $py -I -B -u hesitater_fit.py $h barebriefbase 1
& $py -I -B -u hesitater_run.py $h barebriefbase 1
& $py -I -B -u hesitater_scores.py
```

Use the same commands for `bareequalres` and `onceballadlarge` and all three seeds. [Cases](hesitater_cases.py) · [Practice](hesitater_tape.py) · [Four coefficients](hesitater_cell.py) · [Scoring](hesitater_scores.py)

## First small comparison

On the earlier cases calibration went from 9 to 11 of 17 complete pairs with the proper decisions, against 6 for reassigned practice. Ten successes also passed the page changes. Of 17, ten reversed both choices on the exchange. The two additional paired successes hide three gained and one lost. The pinned count fell from 22 to 20 of 24. Across individual answers performance fell from 31 to 29 of 38.

On the fresh cases there were only 11 pairs, below the minimum. Proper delivered pairs went from 2 to 1, versus zero reassigned. The surviving pair failed the extra proof. All 24 responses to the first question succeeded. Every one was a proposal to consult the document. Nine already had the answer. Including the other requested physical cases made 27 of 28 correct, down from 28. No lost guards or early action in the calibrated writer. The predicted gain on earlier pairs and miss on fresh pairs occurred. The forecast of a changed control was wrong. No promotion.

[All recorded choices](EVERYQUESTION.md) explains why 27/28 is a poor estimate of success across the 16 questions. [The stale-note check](PAPERTRAIL.md) uses the paired controls on these very same writers.

## First small GRU comparison

On earlier questions only four suitable pairs existed. The original and calibration both delivered three and the reassigned lesson one. Two early contacts were recorded with calibration. The new set had 20 matched opportunities. Delivered pairs moved from three to five with calibration, against zero after reassignment. There were zero fully confirmed pairs on **either** panel for this revised GRU. The new panel improved two paired results while the old panel stayed level. The joint forecast missed and neither gate passed. [Per-fit comparisons](metrics/hesitater_decisions_01.csv) include the separate losses and controls.
