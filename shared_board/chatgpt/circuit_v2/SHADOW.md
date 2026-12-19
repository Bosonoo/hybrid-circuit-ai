# Offline ghost pointer

This experiment measures a proposed movement on an already fixed recording. Nothing can move on a real screen. Each recording is generated in memory. It contains only simulated light and measured body feedback. No screenshot, recording of a real person, real application, VM, account, file operation in another application, or live input is involved.

The earlier [small ghost test](joint.py) let the agent's actions change the simulation. An [offline camera](shadow_port.py) instead keeps the recorded cursor still. The model updates its whole state. The first proposed movement can be scored against the target but cannot cause movement, create a visual effect or establish a successful landing.

## Interface

An observation starts as four channels of eight-bit light. The [recording adapter](shadow_port.py) receives one top-down frame, its exposure and observation times in nanoseconds, the physical origin of the recording and the cursor and held levels in the same physical coordinates. It converts BGRA to RGB, ignores alpha and subtracts the origin once. It does not rescale the recorded position by a second DPI ratio. The field locator inside the model still has to find the marked window and its scale. Distinct timestamps distinguish a repeated frame from fresh evidence. The first step assumes 20 ms of elapsed time. No target, presence flag, window location, DPI or label enters the transition.

The existing `lane_bench/screen_bridge.py` supplies only the unbound `MarkerOverlay.update_marker` method. We verify the source digest and give this method a data-only canvas. There is no constructor call, capture object, native window or second policy. The crosshair represents the recorded position plus one proposed displacement. We verify the geometry against the actual proposal. The two commands on each incoming frame are calculated in two independent copies of the same checkpoint and checked for exact agreement. Neither copy sees the other's state or any evaluation label.

## Development test

[The generator](shadow_world.py) makes eight new layouts at each of three display scales. The marked tile is 128, 160 or 192 pixels inside a 1280 × 720 field. This is nearest-neighbour simulation of 100%, 125% and 150%, with physical recording coordinates varied independently. The target is present at the start in four layouts per scale and appears at step four in the other four. The 16 recorded positions in each branch are fixed. Each scale has separate scenes. Differences between scales can include scene difficulty.

[The replay](shadow_replay.py) repeats the same layouts with an ordinary start, hidden cursor, start outside the patch, repeated exposure, no target, dual markers and missing marker. The second input representation moves the screen origin and uses row padding and reordered bytes. Both presentations have identical RGB samples after conversion. The actor sees neither the branch name nor the graded target. The [audit](shadow_scores.py) checks the direction of the first proposed move, the measured window origin, timing, proposals before the target, key or button activity and marker alignment. Hidden cursor results are diagnostic. For repeated exposures, only the repeated portion must be still. An application launch, successful click, correct focus, real DPI conversion or a closed-loop reach cannot be inferred from these scores.

## Reproduce

After [the local setup](COMMANDS.md) and the two checkpoint families, use the following commands. Use the tables and ledger to see which runs have finished.

```powershell
foreach ($s in 3,1,2) {
    foreach ($model in "roundtrip","folio") {
        $tag="v2shadow$model$s"
        & $py -I -B -u shadow_replay.py --checkpoint "v2$model$s/u001000.pt" --name $tag
    }
}
& $py -I -B -u shadow_scores.py
```

## First simulated recording results

All three families missed the joint test. The earlier GREET comparison used the same scenes. The [scene summaries](metrics/shadow_summary.csv) and [trials](metrics/shadow_trials.csv) have zero applied actions. The adapted input and the direct input agreed exactly. Each triple below is seeds 1, 2 and 3. Each seed saw the same 24 ordinary starts and the same branches.

| Test | FOLIO | ROUNDTRIP | GREET |
|---|---|---|---|
| Correct first direction and window, ordinary, of 24 | 20 / 18 / 21 | 20 / 18 / 21 | 20 / 18 / 21 |
| Correct first direction from far away, of 24 | 11 / 11 / 21 | 11 / 11 / 21 | 11 / 11 / 21 |
| Correct window at first proposal, ordinary, of 24 | 23 / 23 / 23 | 23 / 23 / 23 | 23 / 23 / 23 |
| Activity on repeated exposures, ticks | 0 / 0 / 0 | 297 / 297 / 297 | 0 / 0 / 0 |

Hiding the pointer did not change the ordinary totals. Every seed also failed one duplicate panel. No key, button or wheel attempt and no premature motion before appearance. Adding a way back to chat left the first movement scores unchanged and reintroduced stale-frame activity. Test the freshness of the visual evidence used by the return pathway before training a different steering law. These checkpoints predate later desktop variants. No reclassification of DOCK, DIAL, BIFOCAL or the physical mouse gates follows.
