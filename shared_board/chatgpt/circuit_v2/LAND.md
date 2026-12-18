# Where the pen should first touch

A hand can be still and in the wrong place. On one of the 1280 × 720 simulations the DIAL 3 hand pressed 1.5115 px from the first window corner. That failed the 1.5 px rule. The path elsewhere looked fine.

The previous [arrival check](ARRIVE.md) compared the hand's actual displacement with the place on a moving curve that the circuit was trying to reach. The curve is a learned approximation. On the original [GPU observations](metrics/arrival_signals.csv), measured contact came 3.24–5.02 nominal ticks into an entry. The original check trained at 2–4. We kept the same five movements, pen voltages, 0.65 button threshold and position rule.

## One adjustment

[LAND](land.py) uses the eight active word features and the existing 130 phase values. A 2,080-weight linear projection estimates the error between the curve and its touch point. This correction enters only the distance check on a rising press. It cannot aim the cursor. During a return to an interrupted line we continue to compare against the actual saved point. There is no extra state.

Training uses the 144 practice sentences and five labelled stroke starts with 32 samples per start spread over 2–6 nominal ticks. [The fit](fit_land.py) uses ridge regression with a summed loss and penalty 0.01. The sensor is bypassed for this diagnostic. Practice uses the actual characters of the requests, known stroke timing and the desired first point. None of those teacher measurements enter the live controller. The four held noun combinations were excluded from fitting. The claim is limited to these existing shape families.

## Direct contact check

Each column contains 2,560 test perturbations per fit at a range of offsets. The figures count incorrect positive decisions and unnecessary holds. Both controls, the unchanged DOCK model and zeroing the new features, give identical counts.

| Fit | 2–4 before | 2–4 LAND | 3–5.25 before | 3–5.25 LAND |
|---|---:|---:|---:|---:|
| 1 | 8 early, 20 held | 0 early, 10 held | 19 early, 28 held | 0 early, 15 held |
| 2 | 7 early, 26 held | 0 early, 15 held | 14 early, 42 held | 0 early, 10 held |
| 3 | 12 early, 29 held | 0 early, 16 held | 27 early, 28 held | 0 early, 9 held |

All three passed the registered direct test. The mean error in the reference dropped from about 0.05 to 0.000093 px in the first band and 0.093 to 0.000123 in the second. These are [reference errors](metrics/land_contacts.csv) against synthetic teaching positions. A real movement also depends on the image, trajectory, timing and button feedback. It earns credit separately.

## Local reproduction

Use each DOCK parent and a fresh unused output name. The output label `u001000` identifies the inherited checkpoint. LAND itself uses one linear solve and zero gradient updates.

```powershell
foreach ($s in 3,1,2) {
  & $py -I -B -u fit_land.py --checkpoint "v2dock$s/u001000.pt" --name "v2land$s"
}
& $py -I -B -u land_scores.py
& $py -I -B -u test_land.py
```

## Integrated result

LAND 3 failed on the exact same point. It reached 15/16 approved and 16/16 protected endings but still pressed at 1.511510 px on row 13 at tick 389. The pressure output then was 0.9143. Movement resumed one tick later. The full ink hash, pre-interruption state, first ten steps and press timings all agreed with DOCK 3. See the [matched full-size runs](DOCK.md). This overrules the apparent success on generated perturbations. Use DOCK as the reference.
