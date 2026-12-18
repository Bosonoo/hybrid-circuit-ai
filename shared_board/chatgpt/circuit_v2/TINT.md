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
