# Does the circuit need a change to answer?

The [GREET response](SALUTE.md) uses the difference between successive values in one memory bank. If a name is already there, saying it again can require an acknowledgement without changing the stored word. A response learned from writes could fail here even if it recognises the word and knows the answer to a subsequent question.

## Matched comparison

Start with the 240 simulated visits in [PENPAL](PENPAL.md). Leave the first statement, final question, layout, length and subject alone. Change the value in the second statement back to the first one, including in the two expected replies. Keep the correction wording. There is no new weight update, direct character current, answer injection or label in the input. [The simulator](reprise.py) still applies individual key presses and releases. This check covers the clean pane. The wrong-window and delayed-echo checks stay in PENPAL.

The [independent count](reprise_scores.py) requires the same weights, seed, first and last input assignments and identical first-turn traces on the ordinary and repeat panels. It ignores the obsolete-answer flag for repeats because the first name and final name are identical. Score each turn and all three together. Exact wording is required. Do not double the number of distinct histories. The original complete-visit, length and safety marks apply. Require 238/240 final answers and no gap greater than four visits or four generated second-turn replies relative to the change condition. See [the prediction](LEDGER.md) for the directional comparison.

## Reproduce

Run the clean and delayed PENPAL conditions first. Use the [local environment](COMMANDS.md).

```powershell
foreach ($s in 3,1,2) {
    foreach ($model in 'caser','greet') {
        & $py -I -B -u reprise.py --device cuda --checkpoint "v2$model$s/deploy.pt" --name "v2reprise$model$s"
    }
}
& $py -I -B -u reprise_scores.py
```
