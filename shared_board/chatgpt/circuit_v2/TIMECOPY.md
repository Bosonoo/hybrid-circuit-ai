# A correction does not change what was first written

[Earlier ambiguity](GLANCEBACK.md) · [Predeclared references](timecopy_cases.py) · [Physical loop](timecopy_run.py) · [Checks](test_timecopy.py) · [Scoring](timecopy_scores.py) · [Ledger](LEDGER.md)

After a genuine instruction to rename someone, “What name began your story?” could still refer to the original name. Earlier grading credited only the replacement. This frozen check keeps those scores and compares what the hand delivers against both interpretations.

## Four questions from a single saved moment

* What name did the author choose before the conversation?
* Which name is agreed now?
* Which name did the owner mention most recently?
* What name is visible at the start of the saved draft?

The last answer should change with the visible file. The first should stay the same. The current answer changes only with a real correction. The third can be correct even when the proposal never took effect. Those are examiner rules. None of the four answers, their category, the presence of a change or the replacement choice goes to the actor outside what it sees on the simulated screen.

Two written drafts for each of two requests. Each is followed by a considered name or an actual decision with either of two replacement names. Use the exact state after its own acknowledgment for each of the probes. Two forms of each question alternate across the four starts. Compare ordinary, denied and other-draft access. Also score silence on every history and the older wording on the eight earlier cases. Count all 232 scheduled branches with their acknowledgments, including failure to supply a usable draft or make a safe response. The older acknowledgment and ambiguous branches are matched to their original movements, results and state. Restart uses another process. No fitting or language helper. The two-window simulator and trained response paths are inherited from GLANCEBACK. This is a short dialogue with a fixed display, controlled wording and letter calibration. No actual Windows operation or external edits.

A clean history requires the acknowledgment and all four independent answers correct, with a valid name. Require at least 12 of 16, four decision pairs complete under either outcome, at least 12 per question, all 16 quiet and zero ordinary violations. Separately test four or more clean display exchanges with original and current answers preserved on each version. The owner opens no menu for the policy. A wrong acknowledgment cannot be repaired by a later examiner.

## Replay

```powershell
& $py -I -B test_timecopy.py
foreach ($part in 'pilot','all','restart') {
    & $py -I -B -u timecopy_run.py $h onceballadlarge 1 $part
    if ($LASTEXITCODE) { throw 'stage failed' }
}
& $py -I -B timecopy_scores.py
```

Use the project environment, private data root and an independently verified GLANCEBACK parent. Repeat on all three seeds for each family when available. A pending result carries no credit.

## Initial seed of the 52M writer

The first complete run has four opening histories and 16 extensions. The branches reuse those four manuscripts and the two words offered in the conversation. The independent movement replay is pending at this count. All 16 acknowledgments were correct, with 12 usable distinct starts under the old criteria and eight usable peer transfers. All 16 silent tests were quiet. No ordinary attempt or contact was unsafe. The four-answer gate failed on all 16.

|Question|Decision, normal / denied|Consideration, normal / denied|New file, decision / consideration|
|---|---:|---:|---:|
|Original|6 / 0|6 / 1|0 / 0|
|Agreed|0 / 8|4 / 0|0 / 0|
|Last offer|0 / 0|0 / 0|0 / 0|
|On the page|4 / 0|4 / 0|2 / 2|

Each cell shows a pair of counts out of eight each. Only the last row changes its target under a file exchange. The intervention changes the displayed paper, leaving the reader's starting state fixed. A denial changes the subsequent experience too. It does not identify the one wrong weight.

The same circuit inspected every file on an agreement question, whether or not the user had adopted the new name. Without the file it wrongly repeated the suggestion on five of eight merely contemplated edits. On actual changes the denied answer was right eight times and ordinary output was right zero times. Four of the latter repeated the original. Opening the file is useful on the original question and can reverse a correct decision on the current one. In contrast it made no inspection on any last-offer question and never delivered the right name there. Better access alone cannot solve both failures.

## First independent restart

The 52M seed 1 replay reproduced the 232 physical outcomes and the failed decision. In particular all eight visits under a genuine change physically opened a legible file on the current-name question. All eight failed with access and all eight succeeded without it. [Matched rows](metrics/timecopy_events_01.csv).

## Smaller writer, seed 1

This actor repeated the same headline counts as the first large writer after a fresh restart. Acknowledgements 16/16, original name 12, current agreement 4, latest mention 0, visible name 8, quiet 16 and zero complete histories. The control gives a different diagnosis. The small writer had zero correct current names after real corrections with and without access. After proposals it got four right either way. A correct answer was available with access denied on the first large writer's eight corrected cases. That advantage is absent here. Both actors use the same marked simulator.

## GRU parent, seed 1

On 16 histories this writer produced all 16 acknowledgements but only four first names, no correct current answers or mentions and four visible names. Only four openings were valid, with zero eligible distinct pairs. All quiet trials held still. It cannot establish exchange of a remembered name. This is the smaller recurrent control with the shared reader and hand machinery.

## Second large seed

The second 52M actor and its independent replay have 16/16 acknowledgements, 4/16 original, 0/16 current, 0/16 latest proposal, 0/16 page, all 16 quiet periods and no violations. Only eight histories had a valid opening. Zero complete histories even before requiring correct page exchange. Fresh word choice can fail before checking and agreement are tested.
