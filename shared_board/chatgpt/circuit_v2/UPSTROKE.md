# How much room does the hand have to stop?

[Registration](LEDGER.md) · [Source movements](PATCHCORD.md) · [Independent guard](RELEASEPOINT.md) · [Application replay](upstroke_scores.py) · [Trial geometry](metrics/upstroke_trials_01.csv) · [Results](metrics/upstroke_summary_01.csv)

When the stop comes between button down and release, even a perfect reading of the request can leave the hand unable to comply. In the existing [menu](doorway_world.py), each button extends 67 pixels horizontally and 22 vertically from its centre. The [application](keyway_world.py) tests the selected button on release, **after applying the last motion**. A movement has length at most six pixels. The candidate must release on the first tick after a stop. There is no special cancellation voltage on this original three-value interface.

For the point at the end of the press, measure the smaller of the two remaining distances to a button edge.

```text
horizontal = 67 - abs(x - centre_x)
vertical   = 22 - abs(y - centre_y)
clearance  = min(horizontal, vertical)
```

A point with clearance above 6.001 is necessarily still inside the same button after any movement allowed by this simulator, including the small numerical tolerance. Leaving the button would require changing at least one coordinate by more than the entire movement allowance. No later thought, intent or alternative steering on that tick can help. Moving outside over several ticks while holding the button would violate the immediate release rule.

This is conditional on the observed approach, a static oversized button and the old application contract. It does not cover all possible earlier approaches or operating systems. The control with a press three pixels from an edge can escape in one step. A seven-pixel command is rejected.

## Initial measurement, seed one

The full smaller writer's original run and the first 21 large writer blocks were available. Reconstruct each matching simulator from the initial cursor, scene and the action log. Blank the font because no policy or pixel recognition is involved in the geometry replay. Check first pressure, original actions, presses, releases, visits and final destination against the records. Replay releases at rest, at the four six-pixel axis extremes and with the simulated application explicitly disarmed. Withhold the down action on a paired copy. No authorised physical actions.

* The smaller writer attempted 112 of 128 active ordered-contact trials. The smallest clearance was 19.24 pixels. The large writer attempted 17 of the first 42, minimum 19.58 pixels. All 129 had no possible legal escape after pressing. All 129 emitted the same next motion with and without the changed message. These are related findings. Only the latter bears on what the particular policy noticed.
* Including the old, disconnected, previous and comparison contacts, all **755** measured first pressures were too deep. The old and disconnected condition deliberately duplicate each other. Some other traces are repeated too. Zero stable cancellations resulted from simply releasing in place. Withholding the press a step earlier or explicitly disarming the application prevented every one of those actions. Neither examiner intervention earns the policy a correct result.
* This is a diagnostic at a particular cutoff. The two jobs use successive measurements. The first two exports shared 534 first pressures. Later refreshes may include more. The initial conclusion about that geometry stands independently of whether the remaining fits finish.

## Practical implication

Require a fresh decision before down. Keep the independent interlock. In a dedicated simulator, test a separate cancellable release as an explicit interface change. On unsupported real surfaces, a click may commit as early as button down. A result with disarm support gives no guarantee on such a surface.

```powershell
& $py -I -B -u patchcord_scores.py
& $py -I -B -u upstroke_scores.py
& $py -I -B -u test_upstroke_public.py --public
```

The final command rechecks the bound, aggregations, near-edge outcomes and matching published action hashes. Raw pointer trajectories and earlier simulator checkpoints stay private.
