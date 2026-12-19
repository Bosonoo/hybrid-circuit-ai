# Reusing a sharp view within a tick

An optical measurement can be asked for three times before the next frame appears. This happens when measuring the view for the hand, choosing the upper workspace and considering the lower return tray. The 1280-wide [ROUNDTRIP](MAIL.md) route calls the same projection three times. The keyboard needs the unattenuated image and the hand sees a copy with some of the lower tray masked. Those views differ, even within one frame.

[The alternative implementation](one_view.py) shares the projection, the marked lower icon and the receipt check during the current tick. The initial field still decides whether the view is usable. An absent or unverified field cannot initiate either switch. The 128-square input keeps the earlier overlap of the two trays at row 109. FOLIO also keeps the later movement and stale-frame check. If the caller requests an original diagnostic cut the original branch executes. No buffer survives the transition beyond the original state. The same checkpoint can load into either implementation. No new learning, cache across time, image transfer, or hidden command is introduced.

## Checks

- [A processor check](one_view_check.py) loads each original and revised path and checks every tensor in the checkpoint and state. A generated control sequence includes a stale start, marked owner surface, changed content, repeated observations, missing marks, both trays, held inputs, fractional travel and a return page. It runs the same sequence through each implementation with its own state. Method counters must find three crops on the wide display before sharing and one afterward. The native screen must require none.
- [A graphics processor test](one_view_clock.py) uses the same three FOLIO checkpoints. Each trial takes 64 warm ticks then two full stories on the ROOM test. The order is original, shared, shared, original. The ordinary command transfer is common to all four. All outcomes, applied events and final states must agree. The separate replay compares each tensor byte by byte.
- [Scoring](one_view_scores.py) requires a 5% mean reduction in p95 with no fit over 2% worse. A result on this comparison would be separate from the actual 20 and 40 ms goals, the [delivery experiment](STAGING.md) and the endurance test. The small processor audit is a constructed equivalence check. None of these measures speed on a Windows capture.

## Commands

Use [the local Python environment](COMMANDS.md) with all six checkpoints present. The graphics timing pass requires an otherwise idle project GPU. Code and commands alone do not indicate a completed run.

```powershell
& $py -I -B -u one_view_check.py --name v2viewcpu
& $py -I -B -u one_view_clock.py --previous v2viewcpu --name v2viewclock
& $py -I -B -u one_view_scores.py
```

## Numerical result

The local CPU replay found exact agreement for all 78 compared tensors on every tick of both families and all three fits. There were 26 ticks per checkpoint and 12,168 tensor comparisons in total, including 72 active and 84 inactive ticks. The replay includes 120 wide-display and 36 smaller-display ticks. These cases repeat across checkpoints. The input tensor hash takes only 12 distinct values. The [tick records](metrics/oneview_cpu.csv) therefore support equivalence on these examples. They cannot establish the effect on latency or cover arbitrary inputs.
