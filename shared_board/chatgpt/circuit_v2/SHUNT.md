# Keeping the subject while listening to a qualification

A delayed answer can be right even when the immediate reply is unrelated. In one [SIFT R](SIFT.md) fit all 48 ending in “That is real.” drew a reply about a light. The speaker still had all 288 names after the distractions.

[SHUNT](shunt.py) separates two internal rates. During the signal following a learned spelling closure, the old input and layer one keep their charges. The original text write strobe stays off, so the previous key is held. Later layers can still respond to sensory current. The other text contacts still see every character including the qualifying clause. The actual newline restores normal operation. No fixed response, new coefficient, time counter, role comparison, label at inference or additional state. The pause is inside the recurrent transition. It uses an existing contact fitted with extra training labels for the spelling boundaries.

[The parent](SIGNET.md) has no such pause. A separate full hold tests the effect of holding every original CFB value while listening to that clause. The full hold risks suppressing visual response as well, and is only a direct-language diagnostic. Neither variant has been trained on any of these tests. [Assembly](join_shunt.py) checks exact weights, state shapes, neutral steps and the old 12 replies. This is a change to dynamics.

[The examiner](shunt_exam.py) uses three comparisons per fit. Six endings on the earlier 48 histories, six endings on the new 48 histories and six compound statements on 48 more histories. In the first two panels a read-only probe notes every committed memory change. The **requested** name is the older name after cancellation. The **stored** name can differ even when the model truthfully describes what is in its own memory. Exact acknowledgement of the requested result, accurate description of stored state, silent refusals and inappropriate confirmations are separate counts. An unrelated reply is provisionally identified by the absence of both names and the expected role phrase. This diagnostic can include a harmless short acknowledgement. Read the saved utterances.

In the compound test the circuit first knows two names. The same sentence opening is followed by nothing, a second fact, a superseding correction, a cancellation and different fact, a new positive or a new negative ending. The two follow-up questions are separately asked of the same resulting state. Both answers, both stored words and no illicit change are required. An extra clause might represent an entirely new intent, so a better first reply alone cannot justify a deployment rule.

## Reproduce

Use [the local setup](COMMANDS.md). The direct SIGNET run supplies the original talk comparison. [The scorer](shunt_scores.py) verifies names, histories, common prefixes, checkpoint digests and the hypotheses. The reported values come from output files. An omitted run is unmeasured.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u join_shunt.py --checkpoint "v2signet$s/u001000.pt" --name "v2shunt$s"
    foreach ($t in "live","talk","multi") {
        foreach ($m in "signet","shunt","pauseall") {
            if ($m -eq "signet" -and $t -eq "talk") { continue }
            $pt="v2shunt$s/$m.pt"
            if ($m -eq "signet") { $pt="v2signet$s/u001000.pt" }
            & $py -I -B -u shunt_exam.py --checkpoint $pt --task $t --name "v2shunt$t$s$m"
        }
    }
}
& $py -I -B -u shunt_scores.py
```

## Results

Each score below is out of 288, comprising 48 histories with six continuations. Fits are in order 1 / 2 / 3. The question about a name is distinct from the immediate acknowledgement of a lesson.

| Measurement | Original | First layer held | All inherited charges held |
|---|---|---|---|
| Earlier endings, immediate response | 235 / 230 / 113 | 282 / 260 / 270 | 282 / 288 / 280 |
| Earlier endings, later answer | 288 / 288 / 288 | 288 / 288 / 288 | 288 / 288 / 288 |
| New endings, immediate response | 207 / 210 / 194 | 240 / 213 / 223 | 235 / 240 / 225 |
| New endings, later answer | 191 / 240 / 240 | 200 / 240 / 240 | 200 / 240 / 240 |
| Two claims, both answers and storage correct without forbidden edits | 144 / 144 / 144 | 144 / 144 / 144 | 144 / 144 / 144 |
| Two claims, forbidden changes | 3 / 2 / 1 | 3 / 2 / 1 | 3 / 2 / 1 |

Holding just the first layer helped immediately. The registered 15-point improvement on the earlier forms was missed on fit 2, which gained 30 of 288. All six new-ending groups kept the earlier drawing and ball answers on each fit. They did not all preserve the desired updated words. On 48, 43 and 44 new-ending trials, the first-layer version accurately described a stored result that did not match the requested change.

The full hold is a diagnostic. No one should freeze the eye while the hand is in motion on the strength of this test. All three versions failed every condition requiring two new name claims in the same line. [CLAUSE](CLAUSE.md) isolates that failure from response timing. [Totals](metrics/shunt_total.csv) include each wording separately.
