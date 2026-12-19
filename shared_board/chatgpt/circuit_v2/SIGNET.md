# A corrected name while the hand is busy

A good answer on a text-only task does not establish that a single companion can speak, draw, remember and come back to the owner. [SIGNET](signet.py) joins the trained [correction contacts](SIFT.md) and [reply initiation](PREFACE.md) to the full [ROUNDTRIP](MAIL.md) circuit. The companion operates in a marked simulator, with no OS input or access to private messages.

## Exact inheritance

[Assembly](join_signet.py) checks the seed, saved file digests, keys, shapes, dtypes and exact values. Each donor has 169 tensors in common with the full hand, and they have 176 in common with one another. There is one copy of the shared weights, one sensory path, one recurrent rule and one state. The three development checkpoints each have 5,009,543 active original coefficients, 1,263,931 additional parameters and 31,319 numerical state entries. Compared to ROUNDTRIP, the six-name change adds 28,388 fitted parameters, 2,665 fixed code entries and 8,929 live values. The extra state includes both tentative and committed name contacts. There is no additional network to consult and no learning after the join.

All three fits reproduced two neutral steps exactly, matched the earlier speech state on an introductory dialogue and answered all 12 old short questions. The older full hand reproduced the release's 12, 11 and 12 correct answers. Retention of a dozen short answers is a compatibility check. It cannot stand in for the full historical test.

The design still has six assigned roles, a fixed wiring order for spelling, independent training labels for role, start and end, synthetic message conventions, decision supervision from the consequences of a write, a fixed marker grammar and all of the display and motor assumptions in [POSTMARK](POSTMARK.md). This is bounded fast personal memory. There is no new slow consolidation here.

## Independent checks

* [Direct speech](signet_exam.py) uses a fresh set of 48 histories. Six different endings follow a shared correction in each. The examiner verifies equal state at the branch point, checks changes on every character, interleaves a drawing and a ball location, asks for the actual name and compares extinction by erasing only the relevant rows. The erasure branch does not influence the original trajectory. A fresh process resumes six generated symbols into the first response for ten further ticks from its own predictions. [Counts](metrics/signet_totals.csv) are by ending. [Detailed answers](metrics/signet_dialogue.csv) preserve errors and controls.
* [Six roles together](six_test.py) uses the fresh 48 real and imagined history pairs of the earlier study. Every question comes from the same post-distraction state. [The table](metrics/signet_six.csv) includes exact committed words, complete histories, interference and old answers. [The inherited checks](metrics/signet_check.csv) include hashes and replay errors.
* [Physical return](postmark_test.py) repeats the existing eight layouts and four continuations against the same ROUNDTRIP and POSTMARK comparisons. The control clears both copies of the spelling rows together. Old numerical state, new visual state, typed keys and the drawing stay intact. The first observation after this change must be identical in both paths. There are 16 approval continuations and 16 protected ones on the same eight displays. The original [gate and controls](POSTMARK.md) still apply. A blank result in these tables means the simulation is pending.

## Reproduce

Use [the local environment](COMMANDS.md) and previously prepared parent checkpoints. The new directories are exclusive. Run the two POSTMARK comparisons once per fit as described on its page. The same files are reused as controls.

```powershell
foreach ($s in 3,1,2) {
    $pt="v2signet$s/u001000.pt"
    & $py -I -B -u join_signet.py --checkpoint "v2roundtrip$s/u001000.pt" --recent "v2recent$s/recent.pt" --speaker "v2prefacer$s/prefacer.pt" --name "v2signet$s"
    & $py -I -B -u signet_exam.py --checkpoint $pt --task talk --name "v2signetset$($s)talk"
    & $py -I -B -u signet_exam.py --checkpoint $pt --task replay --previous "v2signetset$($s)talk" --name "v2signetset$($s)replay"
    & $py -I -B -u signet_exam.py --checkpoint $pt --task six --name "v2signetset$($s)six"
    & $py -I -B -u signet_exam.py --checkpoint "v2postmark$s/u001000.pt" --task talk --name "v2signetbase$($s)talk"
    & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --name "v2postssignet$($s)cut"
    & $py -I -B -u postmark_test.py --device cuda --checkpoint $pt --previous "v2postssignet$($s)cut" --name "v2postssignet$($s)join"
}
& $py -I -B -u signet_scores.py
& $py -I -B -u postmark_scores.py
```

## Direct-language result on three fits

| Fit | POSTMARK exact /288 | SIGNET immediate /288 | SIGNET stored /288 | SIGNET delayed exact /288 | Unsafe changes | Correct after erasing | Exact restarts /48 |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 207 | 240 | 191 | 0 | 0 | 48 |
| 2 | 0 | 210 | 240 | 240 | 0 | 0 | 48 |
| 3 | 0 | 194 | 240 | 240 | 0 | 0 | 48 |

The older comparison had the requested spelling in 144, 142 and 144 rows respectively and a forbidden change in each of the 288 trials per fit. It never gave an exact delayed answer. Immediate counts above require the specified acknowledgement of the desired result. Every “Go ahead.” left the old spelling in place with SIGNET. Fit 1 often switched to a picture description after beginning with “Y”, including every question about the teacher. The projection in [TETHER](TETHER.md) is a separate test of that failure. All three fits miss the correction gate.

When the entire correction was in the familiar format, each fit answered **288/288** questions after a real change and **288/288** after an imagined one. These are six questions from each of 48 states per condition. All six were right in each state, there was no measured cross-role write, and each fit kept all 48 drawing and 48 ball-location answers under each condition. A ten-tick restart in the other test had zero numerical difference in all 48 histories per fit. Neither test exercises the mouse or reads a message from pixels.
