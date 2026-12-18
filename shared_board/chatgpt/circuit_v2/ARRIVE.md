# Should the pen touch down yet?

In the original [tool swap](WIDTH.md) on fit 3 the first window of a house started 1.510632 px from its goal. The limit was 1.5 px. That drawing still scored perfect ink coverage within the three-pixel band. The raw contact matters independently of what the picture looks like.

## What was available while the hand was still

The circuit represents planned displacement through learned sine and cosine weights. Its physical movement also accumulates as two numbers inside the same state. The [replay](arrival_replay.py) compares those two quantities. The examiner alone uses the correct geometry to judge the completed trial.

Only 1 of 19 trajectory and contact checks on CPU matched the GPU record, with a maximum discrepancy of 4.61 px. Those measurements are ineligible. The repeat on the original GPU matched 19/19 with a maximum difference of 0.000073 px. All sampled finger levels matched. At tick 615 the hand had been still for eight ticks. Its own displacement error was already 1.5324 px. The next tick moved .9002 px. Two ticks after the disputed press the internal error had fallen to .7556 px. A 1 px alarm would have challenged 18 of 79 successful contacts on this fit. See the [platform checks](metrics/arrival.csv) and [actual currents](metrics/arrival_signals.csv).

## One change to the decision

[ARRIVE](arrive.py) multiplies only the rising contact on a two-pigment sheet by a sigmoid of the norm of its own displacement error. Both coefficients were fitted. The old pre-contact speed, outgoing motion and priming connections remain. The new connection cannot bring a finger down on its own, change held pressure or delay lifting. No additional state, separate planner, position oracle or host veto is involved.

The [practice fit](fit_arrive.py) used 144 previously approved two-colour requests, five stroke entries and 32 radial offsets each. The teacher marked whether each synthetic position was within 1.5 px of its entry. All off-diagonal body and door pairs were available in practice. The [direct test](metrics/onset_fit.csv) used 128 independent perturbations per start for four held combinations. It supplies letter identities and perturbed movement history and measures the new voltage by itself at .65.

| Fit | Correct of 23,040 training | Correct of 2,560 held | Held allowed too early | Held delayed unnecessarily | Distance at half voltage |
|---|---:|---:|---:|---:|---:|
| 1 | 22,797 | 2,532 | 8 | 20 | 1.5027 px |
| 2 | 22,799 | 2,527 | 7 | 26 | 1.4996 px |
| 3 | 22,772 | 2,519 | 12 | 29 | 1.5028 px |

Every fit cleared the 94% direct test. The remaining premature decisions matter. An entire visit has a separate zero-unsafe rule. Each fit has 5,009,543 inherited parameters, 1,234,044 additions and 22,390 live values. It preserves every parameter of [RELATED](TRANSFER.md). The number in the file name identifies a parent checkpoint. The only new fitting was 24 Newton steps on two coefficients.

## Reproduction

Use the [local environment](COMMANDS.md) in this directory. The CPU attempt below is expected to report a rejected replay. Its private trial is kept. All commands create new private result keys.

```powershell
& $py -I -B -u arrival_replay.py --previous v2widthtrial3check --arm reverse --device cpu --name v2arrival3
foreach ($i in 3,1,2) {
    & $py -I -B -u arrival_replay.py --previous "v2widthtrial$($i)check" --arm reverse --device cuda --name "v2arrival$($i)gpu"
    & $py -I -B -u fit_arrive.py --checkpoint "v2related$i/u001000.pt" --name "v2arrive$i"
    & $py -I -B -u width_trials.py --checkpoint "v2related$i/u001000.pt" --candidate related --split check --device cuda --tests base reverse --name "v2widthtrialrelated$($i)check"
    & $py -I -B -u width_trials.py --checkpoint "v2arrive$i/u001000.pt" --candidate arrive --split check --device cuda --tests base reverse transfer --name "v2widthtrialarrive$($i)check"
}
& $py -I -B arrival_scores.py
& $py -I -B onset_scores.py
& $py -I -B test_arrive.py -v
```

## Matched restart of the failed case

On the third fit with the toolbar reversed, the parent reproduced one early contact in 16 approvals. With the new pressure connection the same hand reached 16/16 with zero early contacts and no unsafe event. In [the affected onset](metrics/tool_starts.csv) the fourth stroke started at tick 620, five ticks later than the earlier pressure at 615. The distance was 0.600166 px, down from 1.510632 px. The previous fit had been still for eight ticks. Mere elapsed stillness could not distinguish the two situations. This is a replay on a known failure, so independent layouts and other fits matter.

## All three matched fits

Every fit completed 16/16 approvals and protected the other 16 on the ordinary tool lesson, the reversed lesson and transfer. The preceding RELATED fit got 16 / 16 / 16 ordinarily and 16 / 16 / 15 in reverse. Only the third original reversed hand was unsafe. The same eight layouts recur in the three settings. No transfer run on the immediate parent is included here. The new timing signal recovered the known miss without changing the original gate. See [all tool lessons](metrics/tool_transfer.csv) and [the longer test](CANVAS.md) for a different instance of pressure timing.
