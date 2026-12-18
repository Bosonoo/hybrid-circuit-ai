# Who chooses the work area?

Earlier [complete commands](OPEN.md) involved real simulated presses to launch an application, choose its tool and two pigments. The simulator changed from an owner page to a launch screen on a schedule. Here the owner field includes four workspaces. A coloured rim shows which one has focus. Tab moves one step. Enter opens the current workspace. Only a real simulated Enter on the Paint badge reaches the launch screen. Pressing Enter in the wrong place opens an inert view and fails. Staying on the owner page cannot earn a launch.

## What was given to the circuit

[The new connections](dial.py) use four fixed patches below the four possible lines of text. An old 11 × 11 app filter measures the local red minus blue pattern in a 5 × 5 neighbourhood. The policy normalises agreement by contrast and measures the green edge of the rim. Competitors supply the two strongest values from each type of current, plus the strongest overlap and a bias. The associated positions matter. All four icons, the rim convention, fixed location of the tray, stroke task, marked screen and two possible physical keys are supplied design. The mechanism can read only this kind of chooser.

The 18 fitted weights compete for idle, Tab or Enter. The existing fresh owner-page signal and approved request must allow the new response. A held key blocks another from this pathway until release. No correct slot, chosen position, key count, action script, new recurrent state or independent controller enters the policy. The full system retains the numerical charge from the previous tick, including physical keys, focal activity and the read command. All action effects are synthetic.

## What the tests can establish

[Direct fitting](fit_dial.py) uses 4,096 practice strips with single-action labels. [The environment](dial_world.py) supplies every possible on-screen focus for a strip. It measures their light once for this short test. Issued events select the next image. A perfect read here would rely on an assumed approved request. Dimming and two-pixel shifts are held out. With the badge currents exchanged, following the evidence should pick the wrong workspace. With no highlight the circuit should stay still. Neither control substitutes for a complete visit.

[The whole visit](dial_screen.py) starts with a typed conversation and correction. The selector is present while reading the next request, including in protected cases. No approval bit is supplied. The keyboard and observer advance together in [the simulator](dial_scene.py). An independent history stops its focus test at release following Enter or the 96-tick timeout. Only reached launch screens go on to the five-stroke hand and final typed recall. All earlier failures stay in the denominator. The test records proposed and applied events, violations before the guard, exchanged hidden answers, and the exact strokes. [The report](dial_scores.py) checks these counts. A perfect result would still leave later page changes, authentic window rendering, security and Windows interaction unproven.

## Reproduce

Use the interpreter and private data roots from [setup](README.md), and unused output names when records are already present.

```powershell
foreach ($i in 3,1,2) {
    & $py -I -B -u fit_dial.py --checkpoint "v2compare$i/u001000.pt" --name "v2dial$i"
    & $py -I -B -u dial_screen.py --checkpoint "v2dial$i/u001000.pt" --device cuda --split check --arms base mute --name "v2dialscreen$($i)check"
}
& $py -I -B test_dial.py -v
& $py -I -B dial_scores.py
```

## What happened

Every fit reached 2,048/2,048 eligible selections and left all 2,048 invalid strips quiet on each held bank. Removing the focus signal or disconnecting the keys gave no correct selections. All three completed 16 authorised requests and held still on all 16 exclusions in the ordinary eight-layout application exam. Disconnecting just the new keys preserved 32/32 readings and gave 0/16 authorised launches on every fit. Fit 3 also completed 16/16 with rotated badges, 16/16 with dim badges and 16/16 when the first key press was dropped. It recovered with the same 42 delivered presses in that last test, after 16 dropped ones.

```powershell
& $py -I -B -u dial_screen.py --checkpoint v2dial3/u001000.pt --device cuda --split check --arms turned dim miss --name v2dialscreen3checkextra
```

[All end-to-end rows](metrics/dial_panels.csv) · [Direct test](metrics/dial_direct.csv) · [Measured effects of interruption](DOCK.md)
