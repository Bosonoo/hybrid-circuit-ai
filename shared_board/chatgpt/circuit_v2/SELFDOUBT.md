# What makes the hand look back?

[Protocol](LEDGER.md) · [Original task](FLYDESK.md) · [Restore and exchange](selfdoubt_run.py) · [Measures](selfdoubt_cases.py) · [Audit](selfdoubt_scores.py) · [Public replay](test_selfdoubt.py)

A writer might reopen a draft because several next words have similar probabilities. It might also be quite confident about the next word, but its provisional spelling conflicts with an earlier trace. These mechanisms can be separated because the marked desk already uses both inputs.

## What stays the same

After an opening and separately after an interruption, restore the original simulator state and render the question. Check the hashes of the earlier page, previous state, sensor frame and every saved movement stream. A new transition must give the same first choice and light levels. Regenerate the unspoken first word using the same frozen writer. Check its matching signal and the signed inspection drive within 0.00001 of the recorded values. The provisional forecast sees no document. The comparison is with the early electrical trace. The actor has no access to the task scores.

The first two signals are from the question. The five probabilities or summaries are peak, gap, stop, squared mass and entropy over the allowed first pieces at temperature one. The comparison is a separate spelling agreement with an internal electrical signature. The calibrated readout includes their interactions. This means that a single change could leave the output on the same side of a decision threshold even when it changes the drive.

## What changes

Pair two actual responses to the same invitation on the same layout. Exchange either the five signals, the scalar agreement, both, the early word record alone, or the new forecast alone. For the scalar exchange, recompute agreement from both of the other side's arguments. No memories are written. The acknowledgment status, correction control, route and permission stay with the original writer. Use a sham operation and two fresh processes. Report all 24 assigned starts per phase and a subset of paired eligible decisions. No opportunity is invented for an absent opening.

For outcomes use the previously verified simulated hand histories from that start with Files required or denied. The ordinary decision must reproduce the corresponding movement and reply hashes exactly. Count successes less 0.1 per inspection. Replacing one contact this way estimates a single changed access decision. No further learning or device presses are credited to this intervention. Meaningful comparisons require a difference in the *benefit* of looking between the two sides. A successful answer on both with or without looking cannot identify which side needed a check.

## First large writer

On 24 continuation attempts there were 13 requests for the page, 16 correct delivered continuations versus eight with access denied, eight repairs, no spoils and seven strict page effects. Nine pairs had two eligible decisions and distinct valid choices by the writer.

| Signal received from the other sample | Changed choices of 18 | Correct continuations of 18 | Looks of 18 |
|---|---:|---:|---:|
| Sham | 0 | 15 | 11 |
| Five probability signals | 0 | 15 | 11 |
| Spelling agreement | 6 | 14 | 11 |
| Both groups | 6 | 14 | 11 |
| Earlier record alone | 7 | 15 | 18 |
| Provisional spelling alone | 7 | 15 | 18 |

The first prediction held. The comparison influenced six choices while swapping the confidence signals changed none. Only two pairs differed in benefit. Both lower peak and greater disagreement picked the better side on just one of those pairs. Higher entropy picked it on two. The minimum is four informative pairs per seed, so neither explanation passes the test of *useful* selection. On the later name question only one pair survived both acknowledgments and the other checks. These are repeated probes of a designed comparison on one small simulated desk.

## Reproduce

Use verified FLYDESK results. Replace the actor and seed for the other restored parents.

```powershell
& $py -I -B test_selfdoubt.py
& $py -I -B selfdoubt_run.py $h onceballadlarge 1
& $py -I -B selfdoubt_run.py $h onceballadlarge 1 --restart
& $py -I -B selfdoubt_scores.py
& $py -I -B test_selfdoubt.py --public
```

The last step requires only the published tables and Python. Scores ending in 2 count ties as one and wins as two. Divide by twice the number in `contrast`. The `loss10` field is the loss relative to the intact decision in tenths of one answer. The held correction rule can veto an inspection regardless of these signals.
