# Can one checkpoint do the work?

[FOLIO](folio.py) retains every coefficient of [SIGNET](SIGNET.md). It uses the [repeat exposure and movement onset](BLINK.md) inputs and the [joint location of application and focus](GLANCE.md). Both changes are hand designed. They cost additional computation every step. They provide no desired direction, tool or name. There is one CFB, one set of parameters and one recurrent state. The weights remain fixed throughout these tests.

## Evidence to include

- [Build](join_folio.py) checks all tensors, initial values, two neutral observations, an introductory correction and the older 12 answers against SIGNET. Each of the three fits preserved all 12, with zero difference on those comparisons. There are 5,009,543 active original parameters, 1,263,931 additional coefficients and 31,319 live numerical entries. There are no added coefficients or live entries relative to SIGNET.
- [Lineage](folio_origin.py) follows both trained language changes back to the same name examples, earlier DOCK hand and exact ROUNDTRIP comparator. [Direct conversation](signet_exam.py) reuses the correction, six-name and restart panels, with a check against the saved SIGNET trials. Equality on this path should follow from the design. It cannot prove the hand or eye are unchanged.
- [PENPAL](PENPAL.md) tests 240 new word pairs through 720 rendered pages per condition. The message may be unavailable, the echo may be delayed and wrong, and names can exceed training length. The two copies of each question have identical visible input and different right answers. Each complete visit requires all three printed responses or correct inaction in the protected case. Practice, first questions and corrected names are checked for overlap.
- [POSTMARK](POSTMARK.md) tests the full 1280 × 720 visit in two processes. Eight initial situations become 16 approvals and 16 non-approvals. The two extra name pages precede the rest of the visit. After the interruption and painting, the hand has to select the owner's pane again with physical key proposals in the simulator. A copy of the final state loses both temporary and committed name contacts. The examiner compares visible answers with those of the intact circuit. The name test has a separate score from reporting a drawing and recalling a colour.
- [GLANCE](GLANCE.md) tests starting an application with a moving badge and focus. Neither it nor the small sketch scores count as the full visit. The return tray still has a marked geometry. The initial and development visits and the separate safety, pointer, button, key and old-language tests are identified by checkpoint in [the measurements](MEASURED.md).

A FOLIO result requires the exact FOLIO checkpoint. The [recount](folio_scores.py) and [checkpoint index](candidate_table.py) do not carry over a score from ROUNDTRIP, DOCK, GLANCE, BLINK, DIAL or any separately fitted control. This is a simulation, with a synthetic text format, supported glyphs and application markers, predefined paint affordances, six named roles and engineered controls as documented by each predecessor. It is unsuitable for live input.

## Reproduction

Start with [the private directories and environment](COMMANDS.md) and the corresponding [SIGNET](SIGNET.md) checkpoints. Every output directory must be new. Run each reference exactly once in the original studies and use the same settings for comparisons. The complete command list describes the protocol. Only saved results earn a score.

```powershell
foreach ($s in 3,1,2) {
    $pt="v2folio$s/u001000.pt"
    & $py -I -B -u join_folio.py --checkpoint "v2signet$s/u001000.pt" --name "v2folio$s"
    $tag="v2folioset$s"
    & $py -I -B -u signet_exam.py --task talk --checkpoint $pt --name "$($tag)talk"
    & $py -I -B -u signet_exam.py --task replay --checkpoint $pt --previous "$($tag)talk" --name "$($tag)replay"
    & $py -I -B -u signet_exam.py --task six --checkpoint $pt --name "$($tag)six"
    foreach ($k in "signet","folio") {
        & $py -I -B -u penpal.py --checkpoint "v2$k$s/u001000.pt" --device cuda --name "v2penpal$s$k"
    }
    $tag="v2postsfolio$s"
    & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --name "$($tag)cut"
    & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --previous "$($tag)cut" --name "$($tag)join"
    foreach ($part in "check","dev") {
        & $py -I -B -u glance_test.py --device cuda --checkpoint $pt --split $part --name "v2searchfolio$s$part"
        $cut="v2muralfolio$s$($part)describecut"
        & $py -I -B -u open_story.py --device cuda --checkpoint $pt --split $part --style describe --wide --task cut --chooser --name $cut
        & $py -I -B -u round_test.py --device cuda --checkpoint $pt --previous $cut --arms standard --name "v2mailbackfolio$s$part"
    }
    $tag="v2folioverify$s"
    & $py -I -B -u joint.py --checkpoint $pt --tests streams --fresh --modes learned --name "$($tag)streams"
    & $py -I -B -u motor_panel.py --checkpoint $pt --origins 7510039 8620037 --tests fresh new --name "$($tag)buttons"
    & $py -I -B -u keys.py evaluate --checkpoint $pt --origin 5620019 --tests standard wrong absent stale courier faint shuffle --name "$($tag)keys"
    & $py -I -B -u joint.py --checkpoint $pt --tests full --name "$($tag)full"
    $prior="v2folio$($s)devpause"
    & $py -I -B -u rejoin_test.py --checkpoint $pt --split dev --task pause --name $prior
    foreach ($j in 0,2,4,6) {
        $next=$j+1
        & $py -I -B -u return_guard.py --checkpoint $pt --previous $prior --blocks $j $next --name "v2replyfolio$($s)dev$j$next"
    }
}
& $py -I -B -u report.py
```

## Direct checks

The [three builds](metrics/folio_check.csv) matched the corresponding SIGNET comparisons. Each restored all 48 interrupted replies with exactly the same next ten steps. Each answered 288/288 familiar six-name questions in the real-change condition and 288/288 after a hypothetical change, with no measured cross-role interference. On the new endings test each kept 240 of 288 desired names and made no premature or prohibited change. Actual later answers were 191, 240 and 240. Erasure left zero. Immediate acknowledgements of the desired end result were less reliable at 207, 210 and 194. These are character-input results. [LEAF](LEAF.md) separately tests longer messages presented visually.
