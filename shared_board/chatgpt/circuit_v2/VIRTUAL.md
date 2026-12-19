# Holding and releasing on a synthetic surface

[VirtualDevice](device.py) is a single-stream operator wrapper. It can accept, veto or release a command. It does not control an operating system and it is separate from the vectorised simulation exams. The wrapper exercises some requirements for a future isolated session. It establishes no live-device safety result or learned policy score.

## Two counterexamples

A non-Boolean movement command could multiply displacement after the speed check. A held button could also cross from an authorised practice area to an authorised canvas. The [before and after test](metrics/virtual_probe.csv) checks those exact inputs.

| Adapter | Requested speed | Before | After | Still pressed across a change |
|---|---|---|---|---|
| Floating | 6 px | 12 px | 0 px | yes → no |
| Integer | 6 px | 6 px | 0 px | yes → no |

A command must now have a Boolean movement contact and compatible dense numerical tensors. The context flags must be Boolean. Changing surfaces with an outstanding button, key or fraction of a move causes a stop. The virtual body releases before checking any restored position. A returned event cannot hold the body down by reference. An ordinary switch after a release is still allowed. A focus change requires a fresh independently authorised surface, outside the companion.

## Recheck

The [generated sequences](virtual_check.py) contain legitimate holds and releases alongside bad levels, stale frames, changes of surface, malformed inputs and interruptions. The actuator stays stopped after a rejection. These are three new sets with the same histories on both adapters.

| Seed | Valid | Negative | Errors on floating | Errors on integer |
|---|---|---|---|---|
| 1 | 122 | 902 | 0 | 0 |
| 2 | 134 | 890 | 0 | 0 |
| 3 | 137 | 887 | 0 | 0 |

[Counts](metrics/virtual_trials.csv) and [targeted unit cases](test_virtual.py) are independent from the model scores. No payment, training, inference, capture or external device is involved. Heartbeat and focus are simulated fields. A production watchdog and termination during process failure have not been tested.

Use the [local environment](COMMANDS.md). The first command was run with the wrapper from local revision `9e02168` before changing it. The new test script is required in both cases. To reproduce the earlier side, use a separate local copy of the script and earlier wrapper. The hash in the output records which file actually ran. Use new private run names for a repeat.

```powershell
& $py -I -B -u virtual_check.py --before --name v2guardbefore
& $py -I -B -u -m unittest discover -s . -p 'test_*.py' -v -k test_virtual -k test_v2.Events
& $py -I -B -u virtual_check.py --name v2guardafter
& $py -I -B -u virtual_scores.py
```
