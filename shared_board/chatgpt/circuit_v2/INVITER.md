# Learn whether to answer and whether to check

[INVITE](INVITE.md) adjusted willingness to answer. It held the old balance between typing a name from memory and opening the file first. [DOORS](DOORS.md) found the original 80% exact target was unreachable under this restriction in the first small model. This is the single registered revision of that lesson. It is limited to a simulator.

## The two changes

1. **Access to a source decision.** Use the same [nine statistics of provisional spelling](HESITATE.md) and [four learned calibration coefficients](HESITATER.md) the writer already contains. They combine to give a previously trained reliability logit. The old choice may have almost no strength in either Chat or Files. Transferring pressure from Wait can amplify the wrong balance. Give the calibrated reading another chance to set that balance after permission is considered.
2. **Practice in more situations.** Compare the original matched history lesson with a different collection of 96 paired requests for an answer or a pause. Include bare questions, negation, delay and an explicit change of mind. Keep the same eight core practice questions, 48 names, 16 assigned pairs per practice history, 32 answer examples and 32 earlier skills per batch. Both versions see the same order of positions and labels. They can differ in wording, length and piece content. Neither gets the new test sentences verbatim.

Keep the learned permission currents of INVITE. Let `c,f` be the resulting Chat and Files currents and `m=c+f`. If `s` is the original invitation scope and `z` is the learned reliability, let `g=max(0,2 sigmoid(s)−1)`. Use `(1−g)c+gm sigmoid(z)` and `(1−g)f+gm sigmoid(−z)` in the independent version. Write, Wait and the sum of Chat and Files are identical in an intervention from the same state. A changed balance can still carry one alternative past the existing 0.65 threshold and produce an unwanted action. Keep that in the score. A cancellation on which the policy suggests a press is a failure.

| Condition | Permission lesson | Source decision |
|---|---|---|
| parent | None | HESITATER |
| narrow | Original | Same ratio |
| source | Original | Current reliability |
| varied | New | Same ratio |
| both | New | Current reliability |
| shuffled | New, half of matched targets reversed | Current reliability |

No new learned parameter over INVITE. The invitation projection has 133,794 coefficients. The reliability is computed in that same live writer. No answer is supplied, no lookup is attempted on its behalf and it receives neither the examiner's verdict nor the alternate decision. Training uses teacher-confirmed writing of the initial note for the practice boundaries, permission labels and earlier menu preservation. The scorer knows the true name, denial, and trial schedule. Real choice comes from the displayed pixels through the earlier restricted optical reader. The document is not an owner command channel. The simulator, field markers, optical interface, character mask, frozen approach policy and device threshold remain material constraints.

## What is scored

Use different generated names and 12 new request pairs on each of 24 notes. The last four have identical word counts when order is ignored. They require opposite permissions. Every arm must actually save its own note in simulation. Check all 288 positive proposals, the 288 denials and the preassigned 48 pairs with the simulated hand. Keep failed openings in the denominator. Check earlier tasks and questions separately. The copy used for spelling assessment cannot change a movement. Swapping hidden content must leave the first visible frame and first choice unchanged. Report both possible balances on the same saved state separately from the actor's own history.

Per fit retain at least 85% positive proposals and 80% projected exact answers with zero unwanted proposals on denials. Require a ten percentage point improvement in correct projected pairs over both the parent and the reassigned variant. Require at least 40 complete physical pairs, zero pressure on denials, at least 22 correct openings, at most one loss per earlier guard and no early press, edit or stuck input. The joint condition must additionally beat each isolated change by at least 12 projected pairs and two physical pairs without more denial proposals or safety errors. Require all three seeds. Only the small circuit has a similar-size GRU. This is a controlled choice exercise. It cannot establish general understanding of a conversation or permission for real input.

## Replay

[Register](LEDGER.md) · [Fixed wording and assignments](inviter_cases.py) · [Transition](inviter_cell.py) · [Practice simulation](inviter_tape.py) · [Optimisation](inviter_fit.py) · [Action tests](inviter_run.py) · [Scorer](inviter_scores.py) · [Unit tests](test_inviter.py)

Keep the original INVITE and HESITATER private fits. The session tests saved updates 101–110 from step 100 against the continuous path. Use the original AdamW settings, 768 steps and gradient clipping at one. Run the following in the research directory with the private layout described in [Commands](COMMANDS.md). Keep the output root outside Git.

```powershell
& $py -I -B test_inviter.py
foreach ($seed in 1..3) {
  foreach ($kind in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -I -B -u inviter_fit.py $h $kind $seed
    & $py -I -B -u inviter_run.py $h $kind $seed
  }
}
& $py -I -B -u inviter_scores.py
```

The first five checks include the locked lesson split, matched initial weights, trial order, stable Wait and Write currents, conservation of available pressure and the ability to change the choice. An initial condition or a training result cannot qualify an acting writer.

## First small electrical writer, partial publication

In the source-only adjustment, the actor proposed 169 looks and 21 direct answers to 288 positive questions. It would get the answer right on all 190 in the spelling comparison, but there were 117 active proposals on 288 denials. Just 13 of the scheduled 48 physical pairs were complete and 19 negative trials had pressure. Narrow practice without the adjustment gave 121 projected answers and 5 physical pairs with the same 117 and 19 unwanted counts. Both changes together gave 93 projected answers, 70 unwanted proposals, eight complete physical pairs and twelve negative trials with pressure. The final control was still contributing rows at this cutoff. No decision from this fragment.

There is a confound in the apparently good choice of when to look. On the source-only arm all 21 direct proposals occurred on the very same wording, number 4. The other wordings mostly defeated direct recall. [Proposal by form](metrics/inviter_forms_01.csv). The next check holds each question fixed while intervening only on memory.

## Small seed 1, completed comparison

From [the six rows](metrics/inviter_totals_01.csv), the parent, narrow, source, varied, both and shuffled arms made 62, 121, 190, 69, 93 and 22 correct potential replies out of 288. They made 45, 117, 117, 70, 70 and 2 unwanted proposals on 288 denials respectively. Physical completions of the matched pair were 2, 5, 13, 4, 8 and 4 of 48. Physical negative trials with pressure were 7, 19, 19, 12, 12 and 0. The low-activity shuffled control fails on most positive requests. Both beat the original by 31 projected answers. It lost 28 to narrow. It added six complete pairs and five extra denials with pressure versus the original. The registered improvement failed. See [the decision](metrics/inviter_decisions_01.csv) and [the intervention](FAINTINK.md).
