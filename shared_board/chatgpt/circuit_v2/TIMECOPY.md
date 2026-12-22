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
