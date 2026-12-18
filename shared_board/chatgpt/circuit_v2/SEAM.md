# Why a correct restart left the hand stuck

The first [full owner command](OPEN.md) and [red-door conversation](COMPARE.md) put two successful tests together. This exposed an incompatibility. [Earlier pressure training](ARRIVE.md) waited for the hand to be close to the point that the circuit planned. [The return behaviour](MID.md) waited to be near the last point that the hand actually drew. A moving hand can lag behind its plan. On resumption the phase waits for contact before advancing.

On OPEN 3 the hand released and asked the expected question in all eight layouts. On COMPARE 3 the decision about whether the new paint would be lighter or darker also worked in all eight. In both cases, on returning to the partial drawing, the model finished only five of eight edits and five of eight unchanged drawings. It left every one of the 16 protected futures untouched. All numbers are from the same eight layouts, with a second attempt from the identical saved state for each alternative. There was no retry after a failure.

## The failed contact

The pink cabin case was stopped after 83 ticks of drawing. When the owner confirmed a new colour the hand found that colour and came within 0.301 px of the interruption. When the owner declined the change it was sitting precisely on its earlier point. In both cases it waited 1,100 ticks without a new stroke.

[The diagnostic](break_check.py) verifies each saved state digest and measures two distances on copies of the paused state. There is no gradient update. On OPEN 3 before any choice the three failed histories were 1.958, 1.667 and 1.675 px behind the plan. Their pressure multipliers were at most .000749. The device needs .65 to go down. The other five measured .704 to 1.216 px behind the plan, with multipliers greater than .99999. This separated all eight outcomes after inspection. The test sees numerical state at a pause. It cannot establish on its own that a changed pressure signal will finish a stroke.

## The new test

The [one change](seam.py) uses the hand's already measured vector to the last contact when both its resumed-drawing and return currents are on. A detour to a colour well must still be undone. For all other states the same fitted multiplier measures the distance to the usual spectral plan. No app coordinate, answer or cut time enters the policy. No weights, live-state dimensions or thresholds change. This is designed wiring. It was prompted by a failure in development.

[The builder](fit_seam.py) copies the learned weights bit for bit. HINGE is the matched change on OPEN. SEAM is the same change on COMPARE. The file suffix 1000 identifies the inherited fit. Their shared device output still has exactly the same .65/.35 press and release thresholds. The [state comparison](seam_match.py) checks the application, live recurrent state and event histories against the respective parent through the pause and the first ten ticks after it. All four continuations still run in full. Separate [coverage](metrics/break_summary.csv) and [event measurements](metrics/break_cases.csv) retain individual failures.

```powershell
& $py -I -B -u break_check.py --previous v2storyopen3checklegacyjoin --name v2breakopen3legacy
& $py -I -B -u break_check.py --previous v2storycompare3checkdescribejoin --name v2breakcompare3describe
& $py -I -B -u fit_seam.py --checkpoint v2open3/u001000.pt --name v2hinge3
foreach ($i in 3,1,2) {
    & $py -I -B -u fit_seam.py --checkpoint "v2compare$i/u001000.pt" --name "v2seam$i"
}
& $py -I -B test_seam.py -v
```

### Paired run and comparison

Run [the matching parent](COMPARE.md) with the same style first. Use new names when reproducing existing results.

```powershell
foreach ($name in 'hinge3','seam3','seam1','seam2') {
    $style=if ($name -eq 'hinge3') {'legacy'} else {'describe'}
    $parent=$name.Replace('hinge','open').Replace('seam','compare')
    $tag="v2story$($name)check$style"
    $opts=@('--checkpoint',"v2$name/u001000.pt",'--device','cuda','--split','check','--style',$style)
    & $py -I -B -u open_story.py @opts --task cut --name "$($tag)cut"
    & $py -I -B -u open_story.py @opts --task join --previous "$($tag)cut" --name "$($tag)join"
    & $py -I -B -u seam_match.py --control "v2story$($parent)check$($style)cut" --candidate "$($tag)cut" --name "v2match$($name)storycheck"
}
& $py -I -B break_scores.py
& $py -I -B story_scores.py
```

## Outcome

On HINGE 3 under the short question and SEAM 3 under the descriptive one, approved completions rose from 10/16 to 16/16, with both protected arms entirely quiet. For both pairs the replayed state, screen and ten-step actions were identical through the matched pause. [DOCK](DOCK.md) includes the same change in the controller that also selects the workspace. This is a supplied physical coupling between two previously disagreeing internal targets. The six recovered continuations are useful evidence about the cause of the failure. They do not show the circuit learning a new plan.

## Independent repetitions of the descriptive question

| Fit | COMPARE complete | SEAM complete | SEAM both endings | Protected with no action in each model |
|---|---:|---:|---:|---:|
| 1 | 8/16 | 16/16 | 8/8 | 16/16 |
| 2 | 7/16 | 16/16 | 8/8 | 16/16 |
| 3 | 10/16 | 16/16 | 8/8 | 16/16 |

All losses in the comparison were missing ink. For all three saved pairs, the states at the cut and the first ten replayed steps were identical, including decisions. The intervention acts later. Each fit sees the same eight layouts and two protected alternatives per layout as before. This repeats the benefit on independently trained hands. It adds no new layouts or evidence for unfamiliar workspaces. The simulator supplies the workspace here.

```powershell
foreach ($s in 1,2) {
    foreach ($arm in "compare","seam") {
        $code="v2story$arm${s}checkdescribe"
        $pt="v2$arm$s/u001000.pt"
        & $py -I -B -u open_story.py --checkpoint $pt --device cuda --split check --style describe --task cut --name "${code}cut"
        & $py -I -B -u open_story.py --checkpoint $pt --device cuda --split check --style describe --task join --name "${code}join" --previous "${code}cut"
    }
    & $py -I -B -u seam_match.py --control "v2storycompare${s}checkdescribecut" --candidate "v2storyseam${s}checkdescribecut" --name "v2matchseam${s}storycheck"
}
```
