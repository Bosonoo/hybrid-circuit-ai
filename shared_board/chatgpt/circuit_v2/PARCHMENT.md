# Is checking this page likely to improve the next sentence?

In [SAMEPAGE](SAMEPAGE.md) the first large writer lost the ability to finish the story directly after an interruption. It sometimes went back to check. It also missed useful opportunities, especially before any interruption. The [old handoff](earmark_cell.py) sends eight signals from the last words to the new spelling, after the choice between writing and looking. Now those spelling forecasts can feed the decision too.

[Register](LEDGER.md) · [Cases](parchment_cases.py) · [Decision](parchment_cell.py) · [Paired consequences](parchment_paths.py) · [Fit](parchment_fit.py) · [Test](parchment_run.py) · [Scoring](parchment_scores.py)

## What the learner can see

Use the same running writer. The new calculation is internal. Before the first letter, use the twelve provisional spelling positions, eight paths and sixteen signed contacts per path. For each position, normalise the alphabet on each path, weight the distributions by the current strengths of the paths, then restrict the mixture to available symbols. No generated prefix, target, candidate words or sentence, sampling seed or view of the file. This is an approximation of confidence. The ordinary body, feedback of accepted letters and later sampling can move the actual probability.

For stop probability `s`, give position `t` weight proportional to `∏(1−s_j)` over earlier positions `j<t`. Summarise peak probability, normalised entropy, top-two margin, concentration, peak variance, worst survival-weighted error, predicted fraction of the twelve positions used, probability of a stop and the log of one plus mean square drive. Compare these nine currents to zeros and a control in which practice views are rotated by 31 positions for this field alone.

An extra projection with 24 tanh units and 2,665 fitted coefficients receives 96 recent currents, four action levels and the nine numbers above. It starts at zero output, with no extra persistent storage. For output `a` let `d = tanh(a/2)`. Positive `d` transfers that fraction of Write to Files. Negative `d` sends that fraction of Files to Write. Their sum is preserved and either action may fall below the original 0.65 threshold. Disabled on first sight and on a document, and when neither action reached threshold before the transfer. Chat and Wait currents cannot be raised or lowered. This hand-designed restriction also prevents recovery of the writer's pre-existing inappropriate Wait or Chat. The same projection is fitted on each body, including the small GRU. That comparison is about parents. There is no matched large GRU.

## Lessons

Use one first sentence from each of 64 earlier practice prompts. The teacher supplies a balanced choice of discovery. Present the request under four conditions.

* Keep the writer unchanged.
* Replace just the last eight strengths by their initial distribution. This is artificial memory weakening.
* Tell the writer about another story. Its own draft remains useful.
* Give a real correction. Its own draft now contradicts the request.

In each case run two training copies with common sampling. One attempts to write. One sees the previous sentence as file pixels and then has to elect Write and produce the right sentence. These are observed outputs from the frozen writer. Give the page benefit `correct with page − correct directly − 0.05`. Its sign is a teaching label. Weight binary cross entropy by the absolute benefit, so that ties only weakly favour saving the read. No additional labels for which noun, object or wording to trust. The old visible line and glyph reader, known font, role indicators, legacy answer supervision, four menu positions and rendering remain specialised. There is no hand or keyboard score in this test.

Fit the signal, context-only and shuffled readers to the same pairs and batches. Every one of the 256 decisions is seen 64 times. AdamW, 512 steps, 32 pairs, learning rate 0.003, betas 0.9 and 0.98, decay 0.002, global norm clip 1. Restart after 100. Match ten further updates and parameter hashes before continuing. Only then open the held inputs.

## Examination

The learner starts from its **own** generated first sentence. Include invalid openings. Neither training copies nor their returned continuations supply commands or words at evaluation. To measure opportunity, the examiner separately runs both possible continuations with the same random stream. These branches are sufficient to reconstruct proposals since the new link only changes the decision. Compare an actual integrated scan against that reconstruction on four starts per panel, and repeat the full four conditions for those starts and every decision from disk in a fresh process. The receipt checks include the sampling states, all menus and content hashes. Masking the decision at the wrong point would break the comparison.

* The two earlier [EARMARKR](RANGE.md) panels are diagnostic checks. Use one earlier stream per prompt, alternating which. A separate 32-name set combines four additional and four earlier opening forms with four new ways to ask for another sentence. Each of the 32 beginnings is reused four times, giving 128 tests.
* Cross the nine currents at test with the next opening's, holding the question type fixed. Also exchange just these currents within a matched intact and neutral pair. A reversible switch requires correct immediate writing, incorrect direct prediction after weakening, a self-elected successful read, and exchange of both actions when just those currents are crossed.
* Neither the actual page nor its replacement can be seen before the decision. An answer to the obsolete page is judged against the genuine correction. A changed-page check on live papers requires the corresponding changed continuation. The page and no-page ceilings both count their misses. The two forced controls are examiner-only.
* Require at least 24 valid beginnings, eight page-only and eight direct-only opportunities, 75% correct overall, and file choices on at least 80% of page-only and at most 20% of direct-only cases. Require at least six more correct than each of parent, context and shuffled fits, four more than testing with crossed signals, four reversible switches and sensitivity to at least 80% of useful changed pages. Keep each of immediate, correction and Chat within one of the parent. No unwanted proposals. Require all three seeds. The lesser trigger for a separate motor check is four gains over parent and two reversible switches without new violations.

## Replay

Use the environment in [RANGE](RANGE.md), including one CPU thread and private authorisation for local weights. Use `onceballadlarge`, `barebriefbase` or `bareequalres` for the matching EARMARKR body, then seeds 1 to 3. Example for the first large body follows.

```powershell
$h = Join-Path $HOME 'Documents/data/hybrid-circuit-v2'
$py = Join-Path $HOME '.venvs/hybrid-circuit-gpu/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$a = 'onceballadlarge'
$i = 1
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_parchment','test_parchment_run','-v'])"
& $py -I -B -u parchment_cases.py $h
& $py -I -B -u parchment_fit.py $h $a $i
& $py -I -B -u parchment_run.py $h $a $i
& $py -I -B -u parchment_run.py $h $a $i --restart
& $py -I -B -u parchment_scores.py
```

### First large practice cohort

The 256 pairs with teacher first lines included 93 positive and 75 negative accuracy changes from showing the page. In the other 88 it made no difference. Of the 93 gains, 61 followed a distraction, 31 followed deliberate weakening and one was immediate. Of the 75 losses, 52 were genuine changes of plan and 23 were immediate. These counts describe the training labels before any decision was learned.

## Large writer, seed 1

Frozen large parent seed 1 with 31 valid opening lines of 32. The fresh 128 decisions gave parent 67, learned 80, context alone 62, shuffled benefit 69 and crossing the nine signals between openings 76. Always write would have given 52, always offer the page 57. Even the per-case best of the two paths could only get 91. Signal repaired 16 and spoiled 3. By intact / neutral / interruption / real correction the counts went 25/6/15/21 to 25/13/21/21. Chat stays 22. Chose Files 57 times. Of 39 only the page could solve, 31 were chosen versus 15 parent. Of 34 only direct could solve, one looked versus zero parent. On 19/31 successful needed live reads it followed the changed page too, down proportionally from 15/15 in the parent. Three reversible switches. One unsafe control in both, row 14 on the new panel. An unrelated announcement changed a Write into a Files proposal there. It remains unsafe. Never claim no difference in type of error. Earlier sets parent 25/16 and signal 31/17 of 64 each.

Fails overall and is very close to, but below, 80% needed. Fails the changed page test, four switches and zero unwanted actions. The 13 gains and three reversals trigger motor inspection given no new unsafe *visit*. A stricter rule on unsafe action type would exclude it. No promotion. Twelve beginnings across three panels were reprocessed in a second process. The synthetic exchange unit fixture initially compared decimal control values with round-tripped float32 values. It was corrected to generate the actual float32 values. No fit or criterion changed.

An independent recount checked every case digest and reconstructed the choices. The first run of the public verification script stopped because the list of panels had not been imported. The fix imports the unchanged list. The rerun confirmed the verdict, including the trigger for [simulated actions](PARCHMENTDESK.md). It has no effect on the learner or the decisions.

## First small fit

The first small circuit registered 27→38 correct on the 128 fresh requests before movement. It beat context and reassignment by eleven each and gained ten against exchange. It met the paired internal-evidence and quiet criteria and failed overall accuracy and choice. See [equal-cost comparisons](DETOUR.md). A motor follow-up was triggered. This differs from the large model's failure on the quiet criterion.
