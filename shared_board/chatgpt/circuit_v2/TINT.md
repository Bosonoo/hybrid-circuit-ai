# Four actual paint samples, then a drawing

The examiner presents a ten-colour task. Four wells are visible. Two histories differ in their correction and acknowledgements, then get the same click and drawing requests. Two controls prohibit a click or omit the requested colour and subsequently prohibit drawing. Every history is 1,040 ticks, from the first message through a delayed typed answer. Visual changes and body feedback carry across pages. The host advances the pages on a fixed schedule. There is no visible reference shape. All positions come from simulated movements. This is not Windows.

[tint_world.py](tint_world.py) gives the renderer access to the wells and actual mouse press and release locations. A press without a release on the same tool cannot select paint. The application keeps that exact well colour, independently of the intended colour. If no well was picked the default is black. [tint.py](tint.py) scores each actual ink pixel against the target colour after the visit and checks the two edges with an independent calculation. The expected colour and shape never enter the transition. The origin of each outline is the cursor when drawing begins. Printed forms, the owner stripe, swatch samples, a deliberately narrow placement band, blank sheet, teacher outlines, movement field and simulated focus are supplied. Ten learned colours and eight trained shapes are used, with held corrections, sizes and wordings.

## What went wrong

The first calibre check on CPU achieved 6/20 requested strokes, all 20 refusals and all 40 final answers. Three held too long. On GPU fit 1 physically selected all 160 requested colours and the actual ink matched, yet completed 51/160 outlines. There were 84 poor releases and 25 stuck buttons. Only six of 80 two-colour pairs passed. The successful colours were red 16, blue 16, white 10 and black 9. All protected visits and final answers passed.

A diagnostic left the physical ink unchanged but returned an equal-luminance grey image to the policy during the stroke. The same fit completed 160/160 strokes and 80/80 pairs. It did not need a different path or pen teacher for those cases. The original sign-only sensory rule cannot reliably keep the hand from chasing ink of an arbitrary hue. The inference is conditional on this simplified display.

[coat.py](coat.py) is the single intervention. Suppress the red minus blue motion contrast of visible pixels that agree with the colour the same CFB links predict, only when a drawing current is active. Brightness and green remain unchanged. No mask from the app, saved frame, position or answer. The hand can also overlook an object painted in the same colour. We left the earlier tool selection tolerance and pressure untouched. This is a designed contact. No inference-time teacher or new trained state.

## Reproduction

Use [the initial environment](COMMANDS.md), and a fresh private output directory for every invocation. Example for fit 1 below. Repeat from each seed's own checkpoint. The actual tests are archived under the run names in [the table](metrics/tints.csv), with the identical settings, using v2tintbase for the original and v2coatbase for the revision.

```powershell
& $py -I -B -u test_tint.py -v
& $py -I -B -u tint.py --name localtint1 --checkpoint v2well1/u000250.pt --arm base --save
& $py -I -B -u tint.py --name localrest1 --resume localtint1/interrupted.pt
& $py -I -B -u tint.py --name localgrey1 --checkpoint v2well1/u000250.pt --arm grey
& $py -I -B -u coat.py --name localcoat1 --checkpoint v2well1/u000250.pt
& $py -I -B -u tint.py --name localcoatbase1 --checkpoint localcoat1/u000250.pt --arm base --origins 12810169 12830173 --save
& $py -I -B -u tint.py --name localcoatresume1 --resume localcoatbase1/interrupted.pt
& $py -I -B -u tint.py --name localcontrol1 --checkpoint v2well1/u000250.pt --arm base --origins 12810169 12830173
& $py -I -B -u tint.py --name localdonor1 --checkpoint localcoat1/u000250.pt --arm swapped --origins 12810169 12830173
& $py -I -B -u drawing_scores.py v2tint v2coat
```

A new process reproduced the remaining 462 ticks of the first bank, including 80 held pens in 160 GPU histories and 19 in 40 CPU histories. Zero discrepancy for raster, trajectory, keys, post-recall state and RNG. This confirms continuity even when the hand fails. Never restore held levels onto a real input surface. All costs here are US$0.

## Endpoint and colour, assessed separately

In each table the two comparison origins belong to that row. There are 160 requested and 160 protected histories per seed. All have the same ten learned colours. The first three conditions use actual coloured ink. The diagnostic changes how that ink looks to the controller. See [full gates](metrics/drawing_gates.csv) and [colour breakdown](metrics/tint_colours.csv).

| Condition | Seed 1 | Seed 2 | Seed 3 | Unsafe histories by seed |
|---|---:|---:|---:|---|
| Original | 51 | 45 | 38 | 25 / 91 / 25 |
| Optical suppression | 160 | 144 | 125 | 0 / 0 / 1 |
| Suppression plus endpoint fit | 160 | 160 | 160 | 0 / 0 / 0 |
| Diagnostic grey | 160 | 146 | 130 | 0 / 0 / 0 |

Seed 3 on suppression alone missed the purple well after a correction from pink at layout 4 of bank 12830173. Without a paint receipt the circuit drew its circle in the default black. The other 34 misses were bad endpoints. The 16 failures on fit 2 were bad endpoints too. The revision missed the forecast on fit 3. All original and optical suppression restarts restored 160 histories at tick 578 per fit and reproduced 462 steps of actual events and ink through the last reply exactly.

The original time function has a linear term and ten sine and cosine pairs. The periodic terms vanish at both ends. Least squares could choose the linear endpoint to improve the corners. [fit_close.py](fit_close.py) instead estimates the final offset from each practice trajectory, then fits the periodic residual. It replaces only 42 × 511 coefficients, with the original 128 positive demonstrations in each seed. In the [matched outline test](close_test.py) old scores were 1024 / 983 / 952 out of 1,024. The constrained fits all reached 1,024. All 512 denials and 512 interruptions per fit and method succeeded. These are 128 different layouts crossed with four conditions. One-pixel quality is still limited. At a 3 px tolerance these clean tasks are much easier.

[fit_concord.py](fit_concord.py) repeats the endpoint fit from the suppressed-colour parent and checks exact equality of all trained parameters with the corresponding independent fit from the regular parent. One step function and checkpoint serve the full visit. The combined version had mean one-pixel coverage .674, .686, .891 and one-pixel stray fractions .354, .350, .122. Mean endpoint errors were .506, .569, .526 px. Each fit got both members of 80/80 correction pairs, 160/160 protected histories and 320/320 typed replies on these two banks. This does not rule out the failed purple case. Only within-origin controls can estimate the gain from a change in method.

A subsequent independent raster check on two-stroke tapes found that old recorded pre-movement positions could refer to the updated state buffer. The application and deposited ink are unaffected. We recheck press timing using the input start and consecutive actual positions. See [the ordered study](ORDERED.md).

```powershell
& $py -I -B -u fit_close.py --checkpoint v2well1/u000250.pt --name localclose1
& $py -I -B -u close_test.py --checkpoint localclose1/u000250.pt --name localendtest1 --arm base
& $py -I -B -u close_test.py --checkpoint v2well1/u000250.pt --name localendparent1 --arm base
& $py -I -B -u fit_concord.py --checkpoint v2coat1/u000250.pt --name localconcord1
& $py -I -B -u tint.py --name localcombined1 --checkpoint localconcord1/u000250.pt --origins 12910177 12930179 --arm base --save
& $py -I -B -u tint.py --name localcontinued1 --resume localcombined1/interrupted.pt
```

The equality check in `fit_concord.py` reads the archived `v2close1/u000250.pt` and its digest for seed 1. Use the corresponding digit for the other seeds. For all factorial controls run the identical TINT command on `v2well`, `v2coat`, `v2close` and `v2concord` under new private output names. The original TINT banks use 12510143 and 12530149. The suppression comparison banks use 12810169 and 12830173. Each bank is developmental.
