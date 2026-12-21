# A confidence signal before the click

[METER](METER.md) could examine a whole greedy answer because it worked on a discarded copy. The menu has to decide earlier. The original spelling contacts are active when the question is seen. Can they show uncertainty without generating a second reply? Use the existing lasting [RELEVANCE](RELEVANCE.md) checkpoints, one question scan and one state.

## What changes

There are 12 proposed positions with 16 signed contacts each. The new pathway projects all positions through the existing signed alphabet at gain four with the same device mask. This is the spelling term by itself. A free answer also mixes in the regular language output. For each position weight its statistics by the probability of still being in the word. The first position has weight one, and the next weight is the previous weight times one minus the probability of stop. No length, target character or stop indication is supplied. Measure mean maximum probability, entropy, distance between the two strongest probabilities, concentration, variation of maxima, worst surviving uncertainty, expected fraction of the 12 positions in use, chance of termination within the field and energy.

Two learned responses turn these signals into a decision. One estimates readiness from those nine values. A second uses the current and previous context, recent field, source and prior menu to estimate whether to apply the adjustment at all. Initially the change is zero. Only the total current already assigned to Chat and Files can move between them. Write and Wait probabilities are identical at a fixed observation. The winning action may still change, so negative controls remain necessary. The physical starting request also passes through the new contacts. Every utterance still uses the original writer and hand. No second answer or teacher is available at evaluation.

## Lessons and controls

The practice demonstration supplies the correct written note and actual device characters at the beginning only. Grade the frozen writer's own subsequent greedy responses to 13 printed questions per account. Include control requests for silence, writing, explicit inspection and other-story versus current-story changes. Labels for eligibility and provisional correctness are explicit extra supervision. No raw name appears in the menu features. The exercise uses 192 practice accounts. Both arms see the same histories, examples, starting coefficients and update order. The control rotates only the statistical inputs within the same printed question during practice. It receives intact currents at test.

Each of 768 steps uses 16 pairs of correct and wrong answers within the same wording plus 32 observations from the full course. Train readiness, scope and ranking with AdamW at 0.003, betas 0.9 and 0.98, decay 0.002, norm cap one. Repeat the ten updates after 100 and compare saved parameter digests and step records. A unit check initially treated a very likely stop as an exact one. It failed by 0.0000143. The updated check tests the mathematical bound for the surviving tail and exact equality at saturated stop probability. No actor, grade or training setting changed for that correction.

## Prospective exam

Keep the earlier SELFREADR matched decisions separate. They are a development test using restored opening states. For transfer use the assignment registered in LEDGER.md, 24 new accounts by eight new questions. The prior model defines the matches before either new model is scored. All three actors must write the opening with the physical hand. Grade the menu, own-word reply, altered page and blank page. Exchange only the statistics for the matched question. Run the hand on every match and across all 24 cases of the first question. The remaining unpaired cases have first-proposal and diagnostic grades alone. Run other-story, correction, cancellation and explicit-read controls for all 24 cases. No contacts leave the simulator. Use all three seeds of `barebriefbase`, `bareequalres` and `onceballadlarge`. There is no closely matched GRU at 52M.

Require ≥12 matches, ≥75% both decisions correct, ≥70% delivered on both intended routes, ≥75% strong checks among those, ≥50% reversed by swapping the statistics, delivery improvement of at least 20 points over both comparisons, ≥22/24 on the preselected question, no lost openings, no control losing more than one earlier success, zero early edits and no held inputs. Cases and wordings are reused across seeds. A strong ranking in isolation cannot qualify.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_hesitate'])"
& $py -I -B -u hesitate_fit.py $h barebriefbase 1
& $py -I -B -u hesitate_run.py $h barebriefbase 1
& $py -I -B -u hesitate_scores.py
```

Run from the V2 directory with the private data root and parent checkpoints. See [cases](hesitate_cases.py), [electrical transition](hesitate_cell.py), [training observations](hesitate_tape.py), [fit](hesitate_fit.py), [motor experiment](hesitate_run.py) and [independent examiner](hesitate_scores.py).
