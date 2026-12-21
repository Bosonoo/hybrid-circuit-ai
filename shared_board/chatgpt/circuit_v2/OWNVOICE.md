# What happens between two sentences?

[TWINS](TWINS.md) succeeded on a few interrupted stories yet the writer often failed an immediate continuation. [SURPRISER](SURPRISER.md) lets eight competing predictions gain or lose weight as the hand accepts each piece. [Its scan](surpriser_cell.py) starts a new set on a new visual question. Its older recurrent body still advances throughout. Which information is recoverable from each side of this handoff?

## Frozen experiment

* Reproduce 24 open requests from pixels for the Held model, with both existing random streams. Check the actual first menu, image, first probability digest, proposed line and stop against the earlier trial. Include missing or invalid attempts in the unconditional denominator. These are the same draws as before.
* In independent diagnostic copies accept each of four different teacher openings after the very same open request, with identical hero, timing conventions and background. The four experimental conditions are exhaustive because this course recognises four objects. In the ordinary two copies let the model choose. For both types include the final accepted stop. Compare the original terminal state with the same checkpoint with only the update of its eight strengths disabled. Verify every other component.
* Show a continuation question and test that replacing only those strengths by the prior leaves the updated state, proposed action, sampled line and random state exactly equal. It would be a bug if these changed under the inherited reset. There is no intervention on the larger body's other state. The examiner can force a rollout for comparison, including when the menu would have rejected it. The direct criterion still requires Write. Physical submission is a separate [test](TWINS.md).
* Fit four-output linear probes using the **first 16 prompts and their 64 scripted alternatives only**. Each target is the object just produced. Each column is standardised on these 64 rows. Fit a free intercept and ridge penalty 1. A gap of at most one millionth is a tie and counted wrong. Compare seven sites separately. The centred log strengths and their increments are measured at the end of the first line. Prior and cut controls remove the writing evidence at that site. New strengths, 192 signed spelling contacts and 96 other recent currents are measured on the continuation request. There is no access to the probe during the act of writing. Changing the labels cannot change an output.
* Hold out the final eight prompts and four new opening forms from the readout fits. The same eight contain the 16 sampled openings in TWINS. Their proposal scores for the first 52M writer had been seen. They are a transfer probe, unsuitable for final promotion. Earlier forced accuracies include fitting examples. The two small parents include a matched residual GRU. Larger training and size differ. Check all three seeds.

A useful signal needs 28/32 or more scripted decisions, 12/16 or more actual sampled decisions, at least two distinct successful pairs and 16 more scripted decisions than either uninformed control. The registered parity checks must hold. Individual rows in the seven site comparison do not represent independent trials.

## First 52M writer, seed 1

| What the diagnostic reader sees | Scripted / 32 | Chosen by the model / 16 | Both in different pairs / 3 |
|---|---:|---:|---:|
| End of the first sentence | 30 | 14 | 3 |
| Change from before writing | 30 | 14 | 3 |
| Prior or update disabled | 0 | 0 | 0 |
| New strengths on the question | 11 | 7 | 1 |
| Spelling contacts on the question | 11 | 5 | 0 |
| Recent currents on the question | 10 | 5 | 0 |

The same prior fits all four mutually exclusive labels per request. The controls tied, which scores zero by design. A uniform random guess would succeed one time in four. **The writing circuit itself proposed the correct immediate continuation on 4/16 actual sampled histories.** The better 14 is the labelled examiner's score. All 144 earlier and new exposures passed the parity test. These findings motivate passing the evidence to the next sentence inside the model and seeing whether its own writing improves. A spelling signature need not represent an understanding of the object.

## Reproduce

Keep the private parents, test prompts as generated, numerical probes and original answers in the prior SURPRISER layout. No capture or actual operating system access.

```powershell
& $py -B -m unittest test_ownvoice
foreach ($i in 1..3) {
  foreach ($arm in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u ownvoice_run.py $h $arm $i
  }
}
& $py -I -B -u ownvoice_scores.py
```

[Replay](ownvoice_run.py) · [Probe](ownvoice_read.py) · [Recount](ownvoice_scores.py) · [Tests](test_ownvoice.py) · [Ledger](LEDGER.md)

## First two bodies

[Measured rows](metrics/ownvoice_totals_01.csv). The earlier 52M check read 30/32 guided and 14/16 self-produced discoveries from the final strengths on fresh forms. It identified both alternatives in all three pairs of different valid discoveries. The writer itself continued 4/16 unaided. The smaller circuit readout got 32/32 guided and 9/16 self-produced, all nine valid openings. It had just one different pair and continued 3/16. It missed the minimum of twelve and two pairs. The control made all 16 ties on both bodies. Cutting feedback just before the next question had no effect on any refreshed state or continuation. [EARMARK](EARMARK.md) tests giving these currents a route to the next reply. The examiner is absent from training and testing there.
