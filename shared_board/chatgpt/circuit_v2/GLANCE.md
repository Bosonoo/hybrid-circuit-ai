# When the application icons move

[DIAL](DIAL.md) compares focus and identity at four predetermined places. The first question here is whether the same 18 learned weights can still choose correctly when the icons are not at those places. This test keeps the printed request and the already fitted app image. The message tray for the return trip remains the original fixed one.

## How a location corresponds to a visible choice

[GLANCE](glance.py) examines every fully visible 11 × 11 patch in a 128 × 48 region below the text. The old application filter is centred and normalised. The strength at each location is the length of the projection on that filter across red, green and blue, divided by total local contrast. This allows bright or dark marks on a grey surface. Power below .02 has a fixed denominator. Contrast agreement rises from zero at .83 correlation to full strength at .97.

For each possible 19 × 19 focus square, the surround is the two-pixel border. The light difference between mean border and interior is reduced by 2.5 times the variation on the border. This score rises from zero at .32 to one at .46. The strongest rival must be farther than nine cells horizontally or vertically. One current requires agreement within four cells in both axes. Splitting positions into independent horizontal and vertical counts could not supply this check.

The six measurements entering [the fitted decision](dial.py) are a bias, two icon responses, two focus responses and the largest local agreement of focus and identity. A strong Enter therefore requires that the icon and focus match at a joint location. There are no new weights, mutable rows, query strings or currents from the simulator. The fixed area, icon and border sizes, thresholds, four options, Tab order, command paper and original learned crops and key targets are prior information. The 2-D search is dense. One may not infer lower cost or independent gaze from this study.

## What counts

[The isolated experiment](glance_probe.py) runs the actual key contacts and held levels, with permission assumed. It precomputes the sensor response on the four possible focus images because they are static. The circuit's issued keys determine which one it encounters. The examiner accepts wrong choices, counts all proposed events and can lose the first one. Each [panel](glance_world.py) has 2,048 layouts. Half the ordinary layouts are negative. A separate all-negative panel removes two opposite sides of the outline. The same cases are used across seeds and interventions. The [score audit](glance_scores.py) computes the outcome again from the entire tape. Published summaries are collected only after all five panels on a fit have finished.

[The live test](glance_test.py) also requires reading and retaining the original owner request in the running circuit. Each fit sees a matched colour lesson and correction through pixels and real simulated keys, then a 96-tick request. Each alternate rendering begins at the same point in this history. The visible approach has no hidden approval level and no simulated focus information apart from the rendered pixels. The [independent check](glance_visit_scores.py) replays Tab and Enter, including lost and blocked proposals. Each selector result ends at a release or timeout. A success only proves a correct choice on this surface. It does not earn a drawing, a return to the owner, Windows or access permission in general.

## Local commands

Start at [local setup](COMMANDS.md). These commands use unused result names. Record each version in the [ledger](LEDGER.md) before testing. The small and development sets are separate. No sealed cases.

```powershell
& $py -I -B test_glance.py -v
foreach ($s in 3,1,2) {
    & $py -I -B -u glance_probe.py --checkpoint "v2roundtrip$s/u001000.pt" --name "v2glance$s"
}
& $py -I -B glance_scores.py
foreach ($split in "check","dev") {
    foreach ($s in 3,1,2) {
        if ($split -eq "check" -and $s -ne 3) { continue }
        foreach ($arm in "roundtrip","glance") {
            & $py -I -B -u glance_test.py --checkpoint "v2$arm$s/u001000.pt" --device cuda --split $split --name "v2search$arm$s$split"
        }
    }
}
& $py -I -B glance_visit_scores.py
```

## Optical panel results

The [tape audit](metrics/glance_optics.csv) counted 1,024/1,024 successful choices for the search method at each of the four positive layout distributions per seed. Losing the first key still gave all 1,024. The old observer completed 1,024 at the original centres and zero when the marks were scattered, dim or grey. There were zero wrong choices with search and zero presses on all 2,048 damaged outlines per fit. Removing the rim eliminated the positives. Deliberately mismatching focus and identity at the original positions produced 1,024 wrong choices per fit. These are the same 10,240 layouts used with each fit, including negatives, replays and ablations. The known search band, stored icon filter, hand-set optical normalisation, marker shape and synthetic keyboard are substantial support. A selected application on this isolated display is only one step of the integrated task.
