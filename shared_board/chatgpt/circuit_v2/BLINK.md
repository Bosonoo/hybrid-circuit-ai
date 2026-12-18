# Can the hand distinguish new light from a recent repeat?

The [new exposures](REST.md) showed a disagreement between freshness and age. The trained hand had usually seen fresh observations at 0 ms and repeated ones at 80 ms. It received both the freshness bit and a continuous age current. In the keyboard this spanned 0 through 8. On a short repeat the freshness bit reports old pixels while the age current is close to its value on a fresh frame.

## Competing versions

All three use exactly the existing ROUNDTRIP weights. COAST uses the [motion onset condition](rest_hand.py) from REST. It leaves the key hand alone. [BLINK](blink.py) has the same movement condition plus one different sensory input. The age input on the keyboard alone receives 8 for a repeated exposure and 0 for a fresh one. The rest of the circuit still has the actual timing. This convention is supplied. It does not change what key is produced after the network acts. A new timestamp with old pixels and a misreported freshness bit can still be dangerous.

## Matched evidence

[The simulator](blink_test.py) presents identical first frames for the same 200 strings with eight different reported ages and another exposure with fresh light. It measures 16 steps from real rest in each stale trial, with actual movement fed back. An unsafe key is scored even if the application rejects it, including Shift alone. A tick with both a letter and a modifier counts once under key levels. The ordinary and modifier columns can overlap.

Two additional challenges use 1,000 old and 1,000 new distinct strings. The new set has 125 examples at each age and continues without resetting into 128 ticks of live feedback. The ordinary control starts the same 1,000 new strings with the earlier standard delays, dropped keys and focus changes. Subsequent typing is scored separately. No forced correction or correct character is passed into the network. The only intervention by the simulated application is the earlier focus and stale veto and the scheduled lost taps. The simulator owns the marks, aligned card geometry, screen refresh flag and change schedule. A verified keyboard is a separate milestone from pointer, drawing or permission.

The [reader](blink_scores.py) recomputes raw events, age strata, exact strings, compatibility and thresholds from the recorded evidence. [The ledger](LEDGER.md) fixes the cases before running them. The count of stale trials refers to distinct cards within a condition. The ages, fits and variants share cases.

## Reproduction

Use the [local setup](COMMANDS.md). These create separate private checkpoints and do not send device input.

```powershell
& $py -I -B test_blink.py
foreach ($s in 3,1,2) {
    & $py -I -B -u blink_test.py --checkpoint "v2roundtrip$s/u001000.pt" --device cuda --name "v2blink$s"
}
& $py -I -B blink_scores.py
```

## First measured age sweep

On 200 matched fit-3 cards at each of 0, 10, 20, 40, 60, 80, 100 and 180 ms of stale age, the original and COAST each proposed keys in 200, 200, 200, 174, 40, 0, 0 and 0 cards. The original also tried to move on 88/200 at 80 ms. BLINK had no such attempts in the 1,600 matched cases. These are 200 repeated cards. It also remained quiet on all 1,000 separately generated age challenges and all 1,000 of the earlier fixed-age card challenges. On a further delayed copy, all 1,000 completed including recovery of the 250 dropped taps, and 1,000 ordinary copies succeeded. See the [exposure](metrics/blink_exposure.csv), [physical copy](metrics/blink_typing.csv) and [decision](metrics/blink_verdict.csv) records. Distinguish raw pre-veto attempts from applied events. The previous checkpoint still failed the raw test despite the guard preventing the old keystrokes.
