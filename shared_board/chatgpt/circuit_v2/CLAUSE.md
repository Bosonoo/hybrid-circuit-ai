# More than one claim before a reply

Suppose a dog and a cat already have names. The owner changes the dog’s name, withdraws that change, then supplies a different cat name, all in the same message. It is wrong to change neither name or to change both. [SHUNT](SHUNT.md) and its parent SIGNET both missed every such case on the first compound panel.

## Intervention

[The two variants](clause.py) keep the same encoder, six assigned roles, trained preferences and exact inherited weights as [SIGNET](SIGNET.md). They add charge inside the existing state. Neither one starts an extra copy of the model. The original prefix convention, the inherited training labels and the recognition of a full stop as the end of a spelling remain assumptions.

1. REOPEN retains the leading two symbol currents of the message. Once an opening has occurred, a closing current re-arms the local trace from that stored marker. A fresh write gets a fresh time reference. A single decision at a real line ending still applies to all tentative changes.
2. CLAUSE uses the same re-arming but holds a single previous row and the latest local decision. The next opening settles the previous choice inside **tentative** storage. A withdrawn final claim restores only its own provisional row. This lets an earlier accepted correction survive, even in the same role. Any permanent change before the real line ending is an error.

Both allocate the same extra space. The first control leaves the rollback word unused. A raw character is never compared to a name, English phrase or role to trigger a decision. Marker length and local punctuation are supplied structure. No training step occurs during this comparison, and no ghost, desktop or physical typing is involved.

## Tests

[The assessment](clause_exam.py) reuses the SHUNT two-role test with one model per history. A separate panel uses 240 new words, half five and half six characters, two named roles and 48 starts per fit. It independently tests six continuations, including withdrawal of the second of two changes to the same name. On each line the scorer checks the two committed words and asks two questions in separate copies. A correct acknowledgement cannot substitute for either answer. An examiner records changes at every tick. More than one case can share a starting state.

The replay interrupts before any commitment after the first full clause. A fresh process consumes the remaining character inputs of the synthetic language protocol and generates ten characters from its own outputs. The saved state includes the tentative write and eligibility charges. Compare every input response, new memory, score, action and final charge. The [score tables](clause_scores.py) preserve original scores alongside the new arms. A blank table is not a success.

## Reproduce

The original controls are the SIGNET talk and SHUNT multi tests. Use [the local environment](COMMANDS.md) and intact parent files. Run only once with each private run name.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u join_clause.py --checkpoint "v2signet$s/u001000.pt" --name "v2clauses$s"
    foreach ($k in "signet","reopen","clause") {
        $tag="v2clause$k$s"
        $pt="v2clauses$s/$k.pt"
        if ($k -eq "signet") { $pt="v2signet$s/u001000.pt" }
        foreach ($t in "multi","held","talk") {
            if ($k -eq "signet" -and $t -ne "held") { continue }
            & $py -I -B -u clause_exam.py --checkpoint $pt --task $t --name "$tag$t"
        }
        & $py -I -B -u clause_exam.py --checkpoint $pt --task replay --previous "$($tag)held" --name "$($tag)replay"
    }
}
& $py -I -B -u clause_scores.py
```
