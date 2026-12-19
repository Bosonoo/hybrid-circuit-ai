# CASE · Can the key connection learn to release Shift?

[The wire audit](WIRE.md) found a specific difference between a letter produced inside the circuit and a letter that appeared on the page. This test freezes Relink and retrains only the 64 printable columns of `articulate.weight`. All policy choices still come from a single transition. Nothing in the evaluator substitutes a key, corrects the intended letter or injects an answer.

## The controlled lesson

1. Run 24 clean practice histories on the simulator. Use the first value from every THREAD practice block with origin 23010017. Collect the actual last-layer drive, focus, body and held key values for the ticks on which the circuit requested a key. The character stream and future event labels cannot enter the roll-out. Learning runs **after** collection.
2. Use the same recorded examples for 256 CPU Adam updates, learning rate 0.003, clipping at one. Use four random contexts for each of 64 characters per update, seed 23030029 plus the fit. Ask for the ordinary key and four modifier levels for the substituted character in the recorded body state. The US layout, character labels and expected release transitions are supplied for practice. They are never read as answers on the held tests. This balances character practice, including cases where the only legitimate target is a release.
3. Save the examples, model, sampler, random states, optimiser and scheduler at updates 128 and 256. Restore 128 in a new model and optimiser. Compare the parameter tensor, loss, predictions and generator at updates 129–138, then history and all final weights. Check two quiet ticks and the full initial state against Relink. Reload the smaller evaluation file and confirm the only changed parameters are in the 8,192 eligible entries.
4. Run [PENPAL](PENPAL.md) from sight through actual simulated key release on the learner's trajectory. Require no mismatch between the letters the circuit proposed and what was visible, no safety violation, no old loss and at most a two-point loss in generation. Also report the predeclared secondary 99% transfer measure. Completion of the whole conversation has its own stronger criteria. An incorrect predicted sentence that the hand types perfectly can still fail the conversation.

## Reproduce

Use [the setup and variables](COMMANDS.md) in this directory, with the matching [Relink](WIRE.md) weights. Use a new output name for an independent rerun. The scored file is `deploy.pt`. It contains the trained numbers, configuration, step, configuration stamp and release hash only. Do not copy a learning snapshot into the repository.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u fit_case.py --checkpoint "v2relink$s/u001000.pt" --name "v2case$s"
    & $py -I -B -u penpal.py --device cuda --checkpoint "v2case$s/deploy.pt" --name "v2penpal${s}case"
}
& $py -I -B -u penpal_scores.py
```

[Practice and recovery](metrics/case_train.csv) are separate from [the unaided visits](metrics/penpal.csv). The statistics before and after use a fixed draw of 4,096 **training** key contexts. Those figures cannot qualify a checkpoint for the next stage.

## Training and the first failure

Before and after are numbers of correct one-tick choices out of 4,096 balanced practice examples. They use the largest ordinary logit and the sign of the Shift logit. Reporting the operating thresholds separately matters.

|Seed|Recorded request contexts|Ordinary before → after|Shift before → after|Seconds to 256|All old answers|Largest restored difference|
|---|---:|---:|---:|---:|---:|---:|
|1|1,624|4,027 → 4,016|4,090 → 4,096|287.21|12/12|0|
|2|1,624|4,027 → 4,027|4,076 → 4,096|291.03|12/12|0|
|3|1,563|4,010 → 4,010|4,027 → 4,096|289.27|12/12|0|

The prediction failed. Fit 3 fell from 188 to 168 whole clean visits and to 163 with the wrong echo. The new hand stalled between u and r in “your” as long as 72 ticks. In 30 clean and 33 delayed turns the timeout found a key still held. It mattered even when the sentence appeared exactly right. The simulator ends each history after its time limit. These were simulated devices. The first clean fit 1 result fell from 235 to 40. Changing correct projections cost far more than correcting a modifier gained.

## CASE R · preserve correct physical contacts

The [revision](fit_caser.py) computes each candidate's actual levels from key competition and press/release hysteresis on all the original training contexts. Test fractions 0, 1/16, …, 1 along the original update for each printable column. Reject every candidate that makes even one formerly correct practice key or modifier wrong. Keep an unchanged column if no Shift error was seen. Minimise Shift errors, weak releases (still above 0.30 on a depressed Shift that should open), ordinary errors and finally distance from the original. The fractions never enter the running circuit. The combined GREET intervention copies these columns into the [changed subject circuit](SALUTE.md), without another search or training example. Replays must match the seed, parent, untouched weights, fixtures and glyphs. Each arm keeps its own SHA-256.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u fit_caser.py --checkpoint "v2case$s/deploy.pt" --name "v2caser$s"
    & $py -I -B -u fit_caser.py --checkpoint "v2salute$s/deploy.pt" --transfer "v2caser$s/deploy.pt" --name "v2greet$s"
    foreach ($m in "caser","greet") {
        & $py -I -B -u penpal.py --device cuda --checkpoint "v2$m$s/deploy.pt" --name "v2penpal$s$m"
    }
}
& $py -I -B -u penpal_scores.py
```

[Step-by-step recount](caser_scores.py) checks selected fractions, inter-key gaps and the active and protected answers. The delayed echo deliberately inserts extra events. Compare gaps only within the same condition. The clean score is always based on the circuit's own key events and retained sentences.

## Complete full-update comparison

[Paired records](metrics/case_transfer.csv) use the same scene hashes. “Letters agree” counts exact equality of the emitted stream and field, including incorrect utterances. Visible success also requires an exact target. Each active condition has 240 histories and 720 answer opportunities.

|Seed|Clean, Relink → CASE|Delayed, Relink → CASE|Letters agree, clean / delayed|Correct fields, clean / delayed|
|---|---:|---:|---:|---:|
|1|235 → 40|235 → 29|315 / 295|162 / 137|
|2|233 → 233|233 → 233|712 / 712|709 / 709|
|3|188 → 168|188 → 163|672 / 662|646 / 637|

All three completed 240 protected visits without sending a key. None passed either active transfer criterion. This directly rejects deployment of the full keyboard change. The change in spelling control and the circuit's ability to remember are distinct. For example, fit 2 kept all its previous counts, including four unsafe turns. On fit 1, 405 clean lines had different generated and displayed streams without any of those differences being a simple capitalisation error.

## What survived the smaller change

[The per-column comparison](metrics/caser_columns.csv) picked a nonzero fraction on 5, 13 and 24 columns respectively. The three fits made 216, 624 and 1,095 wrong Shift choices before the change, then zero, 91 and 47 after it, in 103,936 / 103,936 / 100,032 practice contexts. The full update lost 669 / 90 / 51 previously correct output combinations. The reduced version lost none on this same practice measure. That is a fitted statistic. It cannot replace typing into the simulated application.

Fit 3 got all 720 proposed character streams into their fields exactly on the ordinary panel. Its 26 wrong acknowledgements were in the proposed text itself. The clean and delayed panels each had 215 whole visits, with 228, 226 and 240 successful turns by position. All 240 foreign-pane trials remained quiet. The three-, four-, five-, six- and seven-letter names yielded 48, 46, 43, 44 and 34 complete visits on the clean display. This fails two length groups and the overall mark. [The subject experiment](SALUTE.md) measures whether the carried address can help while keeping this keyboard unchanged.
