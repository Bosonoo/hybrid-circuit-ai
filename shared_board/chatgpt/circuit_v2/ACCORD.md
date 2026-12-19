# Does a name read belong here?

An older answer described a drawing using six 2s. After fitting the new name store it printed six Rs instead. [The intervention](CROSSTALK.md) found a cat-name read opening during an unrelated drawing. Silencing all such reads could also silence the intended capability. Here the new connection has to decide from the response of the rest of the circuit.

## What was fitted

[ACCORD](accord.py) starts at [DEFER R](DEFER.md). For each of 12 labelled contacts (one write and one read for each of six roles), it measures the mean vector of all 12 onset currents from the original practice course. The radius is 1.1 times the farthest positive distance plus 0.001. Only a winner supported by its own group can reach the older opening rule. The 2,304 labelled positions include both sides of 384 practice names with corrections and questions. There is no new vocabulary, text matcher, task switch, online learning step or state here. The 156 coefficients count 12 centres and their radii. [The fit](fit_accord.py) also makes a 24-coefficient control measuring only the winner's current and a control with the full regions shifted by one role in each group.

The inherited circuit includes 5,009,543 active v1.1 coefficients. The full checkpoint carries 1,252,220 additional parameters and 31,313 live values. The small name store, labelled roles, opening currents, projected symbols, terminal punctuation, electrical thresholds and decision rule are supplied or supervised as described in [THREAD](THREAD.md), [TRAIL](TRAIL.md) and [DEFER](DEFER.md). These checks use direct character currents and the native character predictor. They do not qualify printed text recognition or physical keys. All three fits use the same deterministic development histories.

## What worked and what did not

- On [96 held names each with a drawing](metrics/accord_speech.csv), the full and peak-only fits both said 96, 96 and **91** names and got all 96 drawings right. The shifted control answered zero names on each fit. All three full fits retained every previously correct short answer. The new name was physically present in all five missed cases. The speaker said “I don't know.” The 95% criterion needs 92 of 96 and fails. An answer reciting the drawing is separate from moving the mouse.
- In [48 longer histories](metrics/accord_six.csv), every full fit answered all six name questions correctly in all 48, after both real and imagined messages. The 288 answers on each branch include the five unaffected roles. All 48 drawings and cup answers were correct on each branch. The recorded charges changed in the intended role on 48 real edits and none of the 48 hypothetical ones. We did not observe other-role interference. These are branches of the same histories. The six-role grammar is narrower than the CROSSTALK test.
- [Real and hypothetical bank changes](metrics/accord_bank.csv) gave 2,880/2,880 correct on familiar forms for every full fit. On new wording the totals were 1,680, 1,652 and 1,200 of 1,920 with 240, 28 and 480 forbidden changes. This fails on every fit. The peak control did well on the speech comparison, so there is no basis for attributing that success to the richer radius alone.
- Four unfinished spellings per full fit were saved and read back in another process. All ten next steps were identical, including the pending charge. A successful restart does not fix an inappropriate change. [SIFT](SIFT.md) isolates the evidence after the name.

## Local commands

Start with the [private environment](COMMANDS.md), DEFER R, earlier CROSSTALK controls and the fresh six-role controls. Each launch requires an unused result directory. The parent checkpoints stay at their original paths.

```powershell
foreach ($s in 1,2,3) {
    & $py -I -B -u fit_accord.py --checkpoint "v2deferafter$s/deferafter_late.pt" --name "v2accord$s"
    foreach ($m in "all","peak","shift") {
        $p="v2accord$s/accord_$m.pt"
        $n="v2ax$s$m"
        & $py -I -B -u accord_exam.py --checkpoint $p --task speech --name "$($n)speech"
        if ($m -eq "all") {
            & $py -I -B -u accord_exam.py --checkpoint $p --task replay --previous "$($n)speech" --name "$($n)replay"
        }
        if ($m -ne "shift") {
            & $py -I -B -u accord_exam.py --checkpoint $p --task bank --name "$($n)bank"
            & $py -I -B -u accord_exam.py --checkpoint $p --task six --name "$($n)six"
        }
    }
}
& $py -I -B accord_scores.py
foreach ($s in 3,1,2) {
    & $py -I -B -u initiate.py --checkpoint "v2accord$s/accord_all.pt" --name "v2initfix$s"
}
& $py -I -B initiate_scores.py
```

The [initiation diagnosis](initiate.py) repeats the same 96 speech histories and compares leaving generation alone, supplying only the correct initial letter and supplying the complete lead-in to the name. The examiner also erases only the requested role in both the committed and pending contacts, retaining all other circuit values. It checks the state before each intervention and verifies the original reply. Every forced answer is a diagnosis only. An initial attempt stopped on a duplicated output field before any trial was written. The retry distinguishes the recorded voltage from the assisted lead-in.
