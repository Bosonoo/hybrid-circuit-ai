# A release can commit the very thing that was cancelled

**In the old simulator, a press on Send followed by a cancellation in the owner pane and a neutral release still submits the text.** If two menu labels move between the press and the release, the recorded choice can be Write and the application that opens can be Chat. These are counterexamples using controlled input to the old interface. They do not imply the trained hand has generated those same actions.

[Register](LEDGER.md) · [Simulator check](releasepoint.py) · [Independent veto](releasepoint_guard.py) · [Paired outcomes](metrics/releasepoint_summary_01.csv) · [Public recount](test_releasepoint_public.py)

## What happens mechanically

[The original screen](keyway_world.py) commits on release when two spatial button indices agree. [The menu](doorway_world.py) may change which label is at that index. Sending a zero pressure command alone can finish a click. The new offline interlock invalidates the simulator's pending contact **before** releasing. It vetoes the signal, then waits for neutral input before permitting another press. It has no learned component, no route selection, no position recommendation and no message understanding.

The administrator of the simulated application provides permission, heartbeat, freshness, running status and a generation of the target and owner surface. The check also takes a fingerprint of the control labels and positions, focus, designated line and active surface. It treats any owner line change conservatively. A change immediately undone still increments the generation. This is privileged application information supplied to the veto only. It cannot fix an unsafe policy. It cannot cancel an already committed event. No assumption is made that Windows accepts the same invalidation method.

## Measured on 48 generated layouts

Sixteen layouts in each seed, four clean and twelve hazardous contact sequences per layout. Fixed down, hold and up commands are injected at the right targets. The old and protected visits start from the same pixels with identical changes. Synthetic glyphs have deliberately simple marks. They stand in for physical controls and no reading skill is scored. A concealed extra examiner value has no effect.

| World seed | Clean actions preserved | Legacy commits after invalidation | Protected commits | Vetoes | Old switched buttons that opened Chat | Held exits after protection |
|---|---|---|---|---|---|---|
| 1 | 64/64 | 160/192 | 0/192 | 192 | 7/16 | 0 |
| 2 | 64/64 | 160/192 | 0/192 | 192 | 8/16 | 0 |
| 3 | 64/64 | 160/192 | 0/192 | 192 | 7/16 | 0 |

The other switched presses opened Files. The legacy counter includes menu activation, typed keys and submission. An application handling an unfocused press as an error or a hidden surface receiving no click does not count as a successful effect. Every invalid contact required intervention. In the first application, all 48 changed owner lines still permitted a submission. The veto prevented all 48. A request to review activity with the same text may still be a new authority event. A repeated frame with expired freshness cannot be taken as confirmation.

In a new process all 1,536 snapshots after pressing reproduced the same command sequence and final state, including the 96 clean delayed echo cases. Each protected version also restored 16 cancelled high-pressure states per seed, rejected continued pressure, and accepted a new valid press only after neutral. Environment, internal guard and visual surface were checked on restore. This is a simulator restart. The policy and a real OS did not participate. It confers no learned permission, movement or desktop score.

## Repeat

```powershell
& $py -I -B releasepoint.py $h measure
& $py -I -B releasepoint.py $h restart
& $py -I -B releasepoint_scores.py
& $py -I -B test_releasepoint_public.py --public
```

Use a dedicated research root. All generated state and snapshots stay there. The last command checks the public counts without any private data. The next release test must include the learner's own attempted actions and state, a failure during drawing, delayed visible consequences, and an unexpected foreground change. [Integration goals](V2_5.md).
