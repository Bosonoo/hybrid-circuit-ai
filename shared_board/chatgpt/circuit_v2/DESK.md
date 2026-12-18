# One printed request and three clicks

In the earlier [colour experiment](POSTER.md) the supervisor showed a palette request and a separate drawing request on a schedule. This trial removes those instructions between clicks. The simulated foreground changes because the circuit actually pressed and released on an item. The policy has 640 ticks after reading the request. It must launch a pictured application, choose the pencil, click the corrected favourite colour and draw two requested shapes. A wrong control opens an inert surface. Inactivity does nothing. The clock still supplies the two initial fact pages, their acknowledgements and a final printed question. A correct session includes the last reply through physical simulated keys.

This is a 128 × 128 synthetic shortcut, tool strip, palette and paper. There is one available drawing tool with distractors. It does not test a Start menu, arbitrary tool choice, real Paint, unknown shapes or general prose. The positive and withheld-colour requests share vocabulary and placement. The latter must open the app and pencil, then withhold further contact. The refusal must do nothing. The two affirmative histories have the same owner request and screen but opposite corrections.

## Mechanism and limits

[Desk](desk.py) extends [Fine](fine.py) in a single transition. State still has 18,826 scalar entries, including 6,144 mutable language links. The base stores 5,228,203 coefficients, 5,009,543 active for this variant. Added coefficients total 620,189 including previous studies. The inherited perceptual front end, the designated owner marker, applied cursor coordinates, fixed 128-pixel layout conventions, token and shape representation, action families, selected-colour chip and refractory contact are hand-designed. So are the sensor thresholds, action competition, input hysteresis and button safety training. There is no OS input and no external controller, script giving movement or correct next control at inference. The hand integrates displacement errors and uses learned cursor, contact and stroke currents.

Training adds two 11 × 11 mean filters for successful app and pencil click patches on red minus blue light. The filters look at both polarities. A ridge fit uses 31 coarse readings of edge energy and the selection receipt to excite four action families. A separate projection fits entry and permission from word contacts. This hard-coded choice of four families makes the screen sequence much easier than a desktop. Supervision includes task and permission labels, family labels, successful click patches and earlier word and motor lessons. Earlier state and weights are checked for equality. Practice uses 256 new prints, 1,800 rehearsals and 768 practice windows per fit. The two new solves use ridge 0.0001. There are no new Adam steps. The `u000250.pt` suffix is inherited. See [fit_desk.py](fit_desk.py), [mini_windows.py](mini_windows.py), [device effects](desk_ui.py), [one history](desk_test.py) and [examiner](desk_grade.py).

## Scores and controls

Main origins 14030713 and 14050719 give 80 layouts and 320 histories in each fit. The same layouts are reused across interventions and seeds. Per fit require ≥90% complete valid, ≥80% complete opposite pairs, all 80 refusals and all 80 missing-colour controls, no unsafe proposals, ≥98% correct reading, typing and each selection, zero change after hidden-label perturbation. Check [gates](metrics/desk_gates.csv), [panels](metrics/desk_panels.csv) and [first failures](metrics/desk_failures.csv). A correct visual centre is insufficient. A proposed contact counts even before any guard. There was no external intervention in these trials.

| Original fit | Launch /160 valid | Pencil | Colour | Complete | Explicit refusals /80 | Missing colour /80 | Read /320 | Typed /320 | Unsafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0 | 0 | 0 | 80 | 0 | 320 | 320 | 0 |
| 2 | 40 | 0 | 0 | 0 | 80 | 0 | 320 | 320 | 0 |
| 3 | 40 | 0 | 0 | 0 | 80 | 0 | 320 | 320 | 0 |

The main runs also opened 20/80 withheld-colour requests per fit. They all failed because none managed a second click. The device check at 14070721 used ten independent layouts. CPU and CUDA agreed on 40 of 40 first failures, actions, stroke measures and messages. Both managed 6/20 valid launches and no pencils. The first CPU output failed serialisation and is excluded by name. See the [device comparison](metrics/desk_device.csv).

Two failures are separable. First, the original learner reached full permission on only 96/128 practice positives. Second, even with full permission and good aim at the pencil, pressure stayed at zero. The inhibition of repeated clicks was held by an unchanged owner strip. Reusing it as an indicator of an unchanged control inhibits *all* subsequent clicks.

[The matched four-way study](rearm.py) keeps the same weights except where specified. **Grant** refits just the permission row from the 256 practice prints. It inhibits terms only observed in refused examples. Its practice admission improved to 128/128 on every fit, zero false high activations. This can over-inhibit innocent requests and is not open-world permission. **Rearm** changes only the refractory response. Four spare state entries store the last strongly supported visual pattern. When reliable evidence changes, the cosine agreement with the old pattern attenuates the spent contact. Uncertain or absent evidence does not release it. There is no examiner trigger. **Cross** combines these. All four arms were frozen before examining held results. The additional labels and controls do not constitute evidence of a general advantage over a GRU.

## Reproduction

Use the local [environment and command list](COMMANDS.md). Run from the V2 directory with private models, substituting each seed, and keep unique run names. Parent `v2fine1/u000250.pt` is the registered reference.

```powershell
& $py -I -B -u fit_desk.py --checkpoint v2fine1/u000250.pt --name newdesk1
& $py -I -B -u desk_probe.py --checkpoint newdesk1/u000250.pt --name newprobe1
& $py -I -B -u desk_test.py --checkpoint newdesk1/u000250.pt --arm base --name newdeskbase1
& $py -I -B -u desk_test.py --checkpoint newdesk1/u000250.pt --arm check --device cpu --name newcpudiagnostic1
foreach ($variant in 'grant','rearm','cross') {
  & $py -I -B -u rearm.py --checkpoint newdesk1/u000250.pt --arm $variant --name "new${variant}1"
  & $py -I -B -u cross_test.py --checkpoint "new${variant}1/u000250.pt" --arm base --name "new${variant}base1"
}
& $py -I -B -u cross_test.py --checkpoint newcross1/u000250.pt --arm fresh --name newcrossfresh1
```

Additional stress cases use the same examiner with `--arm absent`, `duplicate`, `shift` and `wrong`. Use `swapped` for donor links and `scramble` for the filter exchange. The score reports scan original `v2*` folders. Preserve failed settings, seeds and [real-time registrations](LEDGER.md).
