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
