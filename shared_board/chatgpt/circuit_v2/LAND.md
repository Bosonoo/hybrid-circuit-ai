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

## Why did the wide display fail?

The [contact trace](metrics/touch_trace.csv) put the failure at a very specific moment. The hand's actual travel and its internal estimate differed by 0.549799 px. A return to the owner's question had replaced a clear 16-pixel marker with a surface where the eye rejected all markers. Its highest-scoring rejected size was 24. Converting the **last movement on the old surface** at the new scale credited only 16/24 of that movement.

The [boundary reconstruction](metrics/scale_boundary.csv) used measured motion from the previous tick. The predicted vector error in both DOCK and LAND matched all eight interruptions to within .000002 px. These are the same eight scenes on each model.

[SCALEBACK](scale_back.py) uses the last accepted field in state to scale the previous physical displacement and defaults to native units if the previous field was uncertain. A new frame still determines the current view and current position. SCALELAND makes just this change on the contact-adjusted hand. Both reuse their parent's complete coefficient arrays. No additional classifier, position label or optimiser step. On SCALEBACK 3 the physical path, old links, personal weights and rendered marks matched the original to the cut. The travel change reached 0.549799 px and the largest difference outside those two currents was .0024643 in the numerical state. State equality **between** versions is not the restart check. Replay is checked against the continuation of each model's own state.

```powershell
& $py -I -B -u touch_trace.py --study land --name v2touchland3
& $py -I -B -u touch_trace.py --study mail --name v2touchmail3
& $py -I -B -u scale_audit.py --inputs v2muralland3checkdescribecut v2muraldock3checkdescribecut --name v2scaleaudit3cuda
& $py -I -B -u test_scale_back.py
foreach ($s in 3,1,2) {
    foreach ($parent in 'dock','land') {
        $stage=if ($parent -eq 'dock') {'scaleback'} else {'scaleland'}
        $key="v2$stage$s/u001000.pt"
        $root="v2mural$stage$($s)checkdescribe"
        & $py -I -B -u fit_scale.py --checkpoint "v2$parent$s/u001000.pt" --name "v2$stage$s"
        & $py -I -B -u open_story.py --checkpoint $key --device cuda --split check --style describe --wide --task cut --chooser --name "$($root)cut"
        & $py -I -B -u scale_pair.py --control "v2mural$parent$($s)checkdescribecut" --candidate "$($root)cut" --name "v2scalepair$stage$($s)check"
        & $py -I -B -u open_story.py --checkpoint $key --device cuda --split check --style describe --wide --task join --previous "$($root)cut" --chooser --name "$($root)join"
    }
}
& $py -I -B -u touch_scores.py
```

The loop gives the full comparison recipe. As elsewhere, use only previously unused names in a fresh private result tree. Read the recorded panels for which trials completed.

## After restoring the missing travel

On the same eight translated layouts, SCALEBACK 3 completed all eight changes and all eight originals with all sixteen waiting and near-request copies protected. It recovered the earlier fact in all sixteen visits. The fourth pressure in the failing row was applied at tick 391 at 1.186552 px, compared with tick 389 at 1.511510. The previous error moved below the unchanged 1.5 px threshold. The second stroke got slightly worse, .612477 to .792385 px. The model's own ten-step replay had zero gap and identical discrete events. There were no unsafe or lingering inputs. My prediction that some drawing errors would survive was wrong on this test. The simulator still showed the next message automatically. [The key-return test](MAIL.md) adds that separate requirement.

## Matched large-display verification after changing the scale connection

The eight layouts, four choices each and three fits use the same starts as the comparable original DOCK tests. The measured physical results were 16, 16 and 15 approved completions for DOCK, then 16, 16 and 16 for SCALEBACK. All six panels protected the other 16 branches. Every approved continuation rejoined the interrupted stroke, reported the expected change or non-change and recalled the earlier answer. On these visits the environment presented the follow-up page. The [keyboard-controlled return](MAIL.md) is a separate experiment.
