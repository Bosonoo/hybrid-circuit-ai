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

## What changed

[RESTATE](restate.py) keeps six more numerical values, one per subject. They indicate which provisional write opened during the current line. On the valid boundary the existing learned choice and draft can also trigger an acknowledgement when the draft matches an already filled name. An empty, ambiguous or rejected contact cannot do this. The old path handles genuine changes. There is no new fitted weight, external instruction flag, hidden text or new generated letter at the interface. The six assigned subjects and an explicit comparison for equality are hand-designed.

|Complete visits of 240, fit 1 / 2 / 3|Changed name|Repeated name|
|---|---:|---:|
|CASER|235 / 233 / 215|236 / 235 / 224|
|GREET|240 / 239 / 240|239 / 238 / 226|
|RESTATE|240 / 239 / 240|240 / 240 / 240|

Each value comes from [the matched count](metrics/reprise.csv). In fit 3 every final question was answered correctly even in GREET. Its 14 misses were at the second response. [RESTATE's full comparison](metrics/restate.csv) gained 1 / 2 / 14 repeat visits and lost none. In the original clean, delayed-error and foreign-window panels the earlier measured event, generation and typed output traces were unchanged. The 12 earlier fixtures survived on each seed. One unwanted proposal on an actual correction remained in fit 2 in both the clean and delayed runs. This is why the [joint gate](metrics/restate_summary.csv) failed for fit 2. The fault was recorded before suppression in the typing simulator. The repeat case by itself passed. This is an acknowledgement of a repeated assignment, with no evidence for interpreting unrestricted conversation.

```powershell
foreach ($s in 3,1,2) {
    $pt="v2restate$s/deploy.pt"
    & $py -I -B -u build_restate.py --name "v2restate$s" --checkpoint "v2greet$s/deploy.pt"
    & $py -I -B -u penpal.py --device cuda --checkpoint $pt --name "v2penpal${s}restate"
    & $py -I -B -u reprise.py --device cuda --checkpoint $pt --name "v2repriserestate$s"
}
& $py -I -B -u reprise_scores.py
& $py -I -B -u restate_scores.py
```
