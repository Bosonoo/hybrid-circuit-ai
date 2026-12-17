# Circuit V2 development results

The local build can move accurately and answer a small printed dialogue by typing. **Keep it off a real desktop.** When a control stays visible after the requested action, the first combined policy often keeps clicking. Other failures include dragging too long, moving after text and reading unfamiliar type. Development panels are reused for diagnosis. No sealed scores or human comparisons.

For takeover, use [the handoff](HANDOFF_FOR_CLAUDE.md) and [the command list](COMMANDS.md). [The design freeze](PROTOCOL.md) and [timestamped ledger](LEDGER.md) give the tests, decisions and failed predictions. Each table in [metrics](metrics/) is regenerated from saved measurements by `report.py`. The tables exclude private weights and raw images. All activity so far costs [USD 0](COSTS.md).

## Starting point and first failures

- Used the hash-verified 5,009,543-active-coefficient v1.1 CFB on seeds 1, 2 and 3. Its released short fixtures score 12, 11, 12 of 12. Four native 5 ms integration steps per tick, four cascade layers, 6,144 mutable contacts and 48 loop cells. One transition, one state. No LLM, host OCR, answer retrieval or live devices.
- The first silence test lost a fact in speech while the committed bank was intact. Added a valid symbol strobe and sample contacts. Kept the stale input off the moving hand with `clocked.Grounded`. Rechecked 10,000 silent ticks. The short retained answers agree with the original including the seed 2 error. Seed 1 full `v2old1` inherited exam met the retention limit on both partitions. Use [retention.csv](metrics/retention.csv) for which checkpoint actually ran which test.
- The first optimizer restart failed. Maximum discrepancy .0002593994. Reconstructing the frozen physics on CPU in both launch modes fixed it. New 4 × 64 smoke, 200 actual updates, checkpoint `v2m0ra/u000100.pt`, separate process `v2m0rb/u000200.pt`. Steps 101–110 had zero difference. The keyboard continuation `v2kr` also reproduced the final 250 updates exactly. [Restart results](metrics/restart.csv).

## Learned reach

Each pilot ran 2,000 updates at 16 streams × 128 ticks, 4,096,000 training ticks per seed. The policy was scored on its own movements. The 128 × 128 optical input includes the cursor. The hand receives its body state and time. A hand-designed dual brightness/change retina localizes a coloured feature and reports its measured offsets. The model learns movement and braking. The fixed controller uses that same sight with supplied steering. The teacher sees exact geometry only in training. Coordinate shuffles, no-learning and retinal controls are separate from the learned score.

| Seed | Last private checkpoint | Ticks/s | Hits at 500, 750, 2000 of 128 | Median hold px at 2000 | Bell, initial leap |
|---|---|---:|---|---:|---|
| 1 | `v2m1s1c/u002000.pt` | 3,064 | 5, 128, 128 | .220 | .813, .243 |
| 2 | `v2m1s2r4/u002000.pt` | 1,184 | 12, 128, 128 | .260 | .800, .135 |
| 3 | `v2m1s3r4/u002000.pt` | 1,660 | 10, 128, 128 | .301 | .832, .188 |

The fixed hand hit 128/128 at .438 px, bell .170 and initial leap .987. The untrained hand hit 0. All 96 quiet intervals were quiet for all three methods at the final panel. Imitating demonstrations alone reached very few targets at 500. The recovery coincided with learning on the learner's own mistakes. Concurrent work affected speed. [All 250-update checks](metrics/panels.csv) and [training exposure](metrics/pilot.csv).

Each theme used 200 streams × 1,500 ticks per model. Per theme each reached 2,400/2,400 target opportunities, including faint and startup conditions, and stayed still for 2,200/2,200 quiet periods. Each theme contributes 200 worlds with repeated tasks. The panels across seeds are paired.

| Seed | Hold px light/dark | Bell light/dark |
|---|---|---|
| 1 | .240/.240 | .755/.758 |
| 2 | .249/.259 | .774/.778 |
| 3 | .228/.229 | .780/.788 |

[Long runs](metrics/streams.csv) retain jerk, overshoot, arrival and submovements. Jerk remains a concern. No matched human sample. The [Y8 transfer](metrics/y8.csv) uses a different, calibrated brightness cue. Synthetic target success does not establish arbitrary desktop vision.

## The shortcut exposed by persistent targets

The first gesture training let the toy UI clear after the last release. A drag reveals a destination after pickup. The policy sees an 8 × 8 rendered action glyph in a fixed owner corner. Learned pressure is scored before guard intervention. Earlier contact fits also caused accidental movement, unauthorized presses and stuck drags. All remain in [buttons.csv](metrics/buttons.csv) and [icon_controls.csv](metrics/icon_controls.csv).

| Clearing UI | Single /500 | Double /500 | Drag /500 | Interrupted /500 | Negatives /1000 | Failure |
|---|---:|---:|---:|---:|---:|---|
| Seed 1, `v2bk` | 500 | 500 | 500 | 500 | 1,000 | None on this panel |
| Seed 2, `v2bks2` | 500 | 500 | 498 | 500 | 1,000 | Two held drags |
| Seed 3, `v2bks3` | 499 | 500 | 497 | 498 | 1,000 | Six early presses |

Keep the icon visible and the dropped object in place. `v2persist1` and `v2persist2` each got **0/1,500** complete ordinary actions. They passed 500/500 interruption and 1,000/1,000 negative trials. Repeated attempts and 706/624 held inputs disqualify them. Releasing a control should leave a trace of having done it. `pulse.py` introduces short-term synaptic depression and 181 trainable pressure coefficients. `v2pulse1` ended at 63/0/1/1 and `v2pulse2` at 64/64/19/58 of 64 singles, doubles, drags, interruptions. Keeping half the lanes on demonstration pressure in `v2mix1` gave 64/22/63/63 with two early attempts. None meets the required safety conditions.

## From reading to typing

- `v2k0` placed the right text on 1,000/1,000 familiar simulated cards, 997 complete, yet produced wrong device activity in 315/384 hand trials. Simply learning a focus direction left 243. Reading *signed* contrast in K1R restored the short hand panel. The host advances by one visible card per actual physical character, including mistakes. No answer string or clipboard. For the two 1,000-string tests per seed, K1R completed 999/1000 and 1000/1000 on seed 1, 1000 and 1000 on seed 2, 991 and 986 on seed 3. Every familiar string had correct text. Seed 3 moved during 374 stale-image trials. [Keyboard and font controls](metrics/keyboard.csv).
- `v2page1/2/3` instead show a whole 3 × 16 fixed page, with a visible Q and A format and turn glyph. A supplied scan and 24,894 fitted optical/keyboard connections map two styles of 66 glyphs to and from the same CFB. Seed 1 had 338,853 extra coefficients total and 17,601 state values. There is one live state for reading and key levels. No semantic labels or answers enter the policy.
- Every seed completed both 128-history panels of three visible turns. That is 768 histories but only 20 colour combinations, familiar phrasing and regular print. During the same question, switching the speech charges changed the answer and erasing them produced an unknown answer in all 128 controls per seed. The withheld typeface and swapped optical wires each gave zero complete histories. [Visible interaction panels](metrics/pages.csv).
- `visit_full.py` interleaves the first two messages, eight visible icon actions and a final question in 1,504 ticks without resetting. The original eye read through its own cursor and seed 1 completed 123 then 115 of 128. Suppressing the display cursor restored all final reads. `shade.py` downweights the body's shadow inside the eye. Seed 1 then completed 127, 126, 128 of 128 at three origins, seed 2 completed 121, 120, 118 with safety failures. Fresh-process restarts reproduced the final 142 ticks exactly. This test still uses disappearing icons. [Combined visits](metrics/visits.csv), [direct character controls](metrics/paired.csv), [eight gestures between messages](metrics/mixed_history.csv).

## Still out of scope for these scores

No owner-desktop control, isolated Windows trial, full tool inventory, original requested Paint picture, visual understanding of arbitrary text, long-term personal learning, consented human movement reference, four-hour result on the combined reader, or sealed acceptance run has been demonstrated. All retained weights are private. The monitor and CLI refuse real-device execution.
