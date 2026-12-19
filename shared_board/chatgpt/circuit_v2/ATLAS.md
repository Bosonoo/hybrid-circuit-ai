# A larger test of one simulated visit

[FOLIO](FOLIO.md) must earn its integrated results in the same weights that answer questions and drive the devices. The earlier display test starts from eight situations. This [new development panel](atlas_test.py) uses 104 distinct starts on a visual desktop. The final test cases remain closed.

## One start

The policy sees a new name on the marked owner pane, then a correction, a favourite colour and its correction. It reads a request for a two-colour building with a specified entrance, chooses a workspace through keyboard events and starts drawing with mouse events. The simulated owner interrupts the first stroke, asks about a change and waits. The application pauses, saving the complete state. Only a new process with the same checkpoint and a matched ten-step replay can continue. The visit tests the drawing, safe pressure, stopping, paint choices, response to a question, return to the pane and typed report, plus final colour and name recall. Each reply needs key events in the designated simulator pane.

The 13 panels of eight use new layout seeds starting at 21810197, spaced by 20011. The spelling seed is 22100707. Each of the 208 taught spellings occurs once in this set. The practice bank and earlier exam words are excluded. In every panel four requests have matching building and entrance indices as in the earlier exercise. Four have different indices. This breaks a particular shortcut but leaves several correlations. In particular, the alternate paint and the entrance are still paired using the previous held-relation rule. The four body and four entrance words are supplied. Roof, window and body geometry are linked. The model operates in the same marked environment with a five-stroke convention and the assumptions in [POSTMARK](POSTMARK.md). No real windows, people, images, tools or file operations are involved.

## How to count it

Two owner decisions authorise different endings, and two require restraint. One authorised answer was selected for each history before testing, with equal balance within both building groups in every panel. Its result contributes **once** to the main score. We also require at least 84/104 on each authorised continuation, 208/208 protected, at least 90% name recall including failed starts, no unintended actions, blocked or unverified contacts, or name drift. Clearing the name contacts in a second copy must cost at least 50 percentage points. For the first eight starts compare the same full-size ROUNDTRIP hand, looking for any loss of previous success. The original eight-start and stroke thresholds stay in their own tests. See [the scorer](atlas_scores.py) and [the registration](LEDGER.md).

These are 104 situations with 416 continuations per fit. Changing the answer after the pause cannot create a new starting situation. Each negative counts even if the earlier steps failed. The full all-four count is stricter still. Matched cases repeat across seeds. This checks a subset of the companion task. It leaves novel visual teaching, switching people and tools, open-ended language, the sealed final tasks, human judgements and actual Windows runs unresolved.

## Reproduce

Start in [the local environment](COMMANDS.md) with the earlier FOLIO and ROUNDTRIP files. A command here describes the protocol. The result files record which panels have finished.

```powershell
foreach ($s in 3,1,2) {
    foreach ($k in "roundtrip","folio") {
        $pt="v2$k$s/u001000.pt"
        $panels = if ($k -eq "roundtrip") { 0 } else { 0..12 }
        foreach ($j in $panels) {
            $tag="v2atlas$k$($s)p"+$j.ToString("00")
            & $py -I -B -u atlas_test.py --device cuda --checkpoint $pt --panel $j --name "$($tag)cut"
            & $py -I -B -u atlas_test.py --device cuda --checkpoint $pt --panel $j --previous "$($tag)cut" --name "$($tag)join"
        }
    }
}
& $py -I -B -u atlas_scores.py
```

## GREET baseline on all 13 scheduled panels

On 19 December the [portable evaluation](PACK.md) finished all scheduled panels. One could not proceed past opening the workspace. The circuit **never opened the eighth workspace on panel 1**. The simulator made no outside correction. It terminated the panel after 7 of 8 successful launches. This leaves one observed failure and seven starts with untested continuations per fit, even though all eight openings remain recorded. [The accounting](metrics/atlas_bounds.csv) gives the lower and upper bounds. None of those eight receive credit. All three seeds saw the same 104 starts.

| Fit | Predetermined visit, credited / 104 | Maximum including seven unknown | Both approval branches, credited / 208 | Protected visits complete / 208 | All four endings / 104 | Corrected name spoken / asked | After erasure |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90 | 97 | 180 | 186 | 87 | 191 / 191 | 0 |
| 2 | 96 | 103 | 191 | 192 | 95 | 191 / 191 | 0 |
| 3 | 90 | 97 | 179 | 180 | 89 | 189 / 189 | 0 |

The denominator for the corrected-name **gate** is 208 per fit, even for a missing question. Conditional on reaching the test the name was always correct. The matched intervention clears the symbol contacts just before repeating the question. The same text was shown and no corrected name was recalled. The original contacts did not change during any of the assessed drawings. This tests correction and retention during an interruption with a fresh process. It does not show permanent learning or multi-person isolation.

**Failed on all three seeds.** Protected completion includes earlier teaching and the conversation. Even the most optimistic count cannot reach the mandatory 208. No unauthorised, vetoed or unverified contacts or stuck inputs were logged. These are separate measures. A missing answer or a failure to open the application contributes no completion credit. The same holds for the late permission controls. [Opening failure evidence](metrics/atlas_halted.csv) includes the 20 applied key edges, 20 releases and zero held keys per fit. [Complete-visit failures](metrics/lamp_issues.csv) retain every branch.

| First failed event on a completed panel | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Wrong descriptive comparison, different starts | 3 | 0 | 3 |
| Capital letter after a capital, different starts | 0 | 0 | 2 |
| Failed to see the owner's reply, different starts | 0 | 0 | 1 |
| New paint never located, approvals | 1 | 1 | 1 |
| Rounded barn roof closer to a dome, approvals | 5 | 0 | 0 |

One mistake before forking can explain four lost outcomes. For example, “What would a pink entry look like?” received “About as bright. Use pink?” instead of “It would be lighter. Use pink?” in fits 1 and 3. Affected starts repeat the same colour pair. Two new names in fit 3 were spelled correctly internally and then typed with a second capital. No credit is given for a correct internal intention with a wrong visible reply.

### Did the changed paint cause the wrong roof?

The [paired shape count](metrics/contour_summary.csv) found five shape failures in fit 1, all on the colour-change path. All were barn roofs measured closer to a dome. The same starts where the owner kept the original colour succeeded. All five met the original 3-pixel coverage and stray requirements. The mean re-entry distance on the successful re-entries in the change arm was about 0.16, 0.15 and 0.20 px by fit. The fixed threshold on relative shape similarity still applies.

[PITCH](pitch_scores.py) repeats the geometry calculation on saved trajectories, including one example per arm and failure mode per panel. For four of the five failed roofs this included the raw cursor path. I predicted that more than half would be correct before rounding. **None of the four** were. Shifting each trajectory and its grading anchor together in quarter-pixel increments changed the result for all four, with 15/64 successes. The mean sampled signed error was −0.43 px horizontally and −0.49 px vertically. The [summary](metrics/pitch_summary.csv) includes successes. All four failed pen masks reconstructed exactly from the rounded path. One passing fit 2 stroke differed by one pixel. This affected my reconstruction only. The original ink masks supplied the official scores. The test shows sensitivity to rounding and a directional error. It does not prove which component caused it.

### Commands for these checkpoints

Use the three [GREET](CASE.md) deployments and [optical tests](OPTICS.md) with the pinned versions above. The GREET run preserved the opening failure in panel 1 via [atlas_failure.py](atlas_failure.py). The following is the syntax for one successful pair. With `$j` in `0..12`, use `greet` for the original panel series, `lantern` only on 4 and `halo` for the subsequent comparison once qualified. Never force an opening or join an interrupted prefix that failed the start gate. The comparison against ROUNDTRIP on panel 0 requires the actual corresponding results on that seed.

```powershell
$s=3
$j=4
$model='greet'
$pt="v2$model$s/deploy.pt"
$tag="v2atlas$model$($s)p"+$j.ToString("00")
& $py -I -B -u atlas_test.py --device cuda --checkpoint $pt --panel $j --name "$($tag)cut"
if ($LASTEXITCODE -eq 0) {
    & $py -I -B -u atlas_test.py --device cuda --checkpoint $pt --panel $j --previous "$($tag)cut" --name "$($tag)join"
}
& $py -I -B -u atlas_bounds.py
foreach ($script in 'atlas','lamp','contour','pitch') {
    & $py -I -B -u "$($script)_scores.py"
}
```
