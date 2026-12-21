# Should looking at the page mean quoting it?

[Register](LEDGER.md) · [Contact calculation](quotation_cell.py) · [Run](quotation_run.py) · [Examiner](quotation_grade.py) · [Tables](quotation_scores.py) · [Checks](test_quotation.py)

In [GIFTBOX](GIFTBOX.md) the page contact is already enabled when a writer chooses to inspect. If the file says a colour and a question asks for a location, a perfectly remembered spelling can displace a correct answer. The number of times the writer looks is fixed in this comparison.

1. Restore the matching writer and reproduce its free or supplied opening, interruptions, branch states, attention decision, voluntary screen contacts, original words and final state fingerprints. The earlier vocabulary, timing, learned visual contacts and forced end-of-word release stay in force.
2. On an admitted inspection, compute the dot product of the provisional next-piece probabilities and the first visual spelling probabilities. Divide by the largest provisional probability. Both include stop, use the same vocabulary mask, and come from the writer's own activations. This quantity is the average relative support for the page's first piece. It cannot determine whether the rest of a word is right.
3. Permit the spelling contact only at support of at least 1/32 and nonempty activity. A declined spelling still leaves the observed page currents in the state. Run the resulting continuation on its own feedback to stop. Check each output against the matching previously recorded branch. Compare with denied access, the earlier writer and a diagnostic that takes the sign of the original visual permission. That last control uses the previously recorded conditional outcomes.
4. Within each question batch, uniformly reassign the same number of admitted quotations among inspected pages. Count 128 deterministic draws and calculate their exact expected total from the conditional outcomes. The examiner uses the ground truth only after speaking. The full score and narrower harm threshold are in the dated register. Repeat the independent restored cases from the parent. Keep supplied beginnings and incomplete checks separate.

Free starts, forced starts, simulated glyphs and incoming language use the [same controls as the parent](GIFTBOX.md). No OS input or owner material. Keeping a spelling out of the reply cannot itself teach the circuit to infer from what it saw.

```powershell
& $py -I -B test_quotation.py
foreach ($phase in 'free','free_restart','given','given_restart') {
    & $py -I -B quotation_run.py $h onceballadlarge 1 ordinary $phase
    if ($LASTEXITCODE) { throw 'Comparison stopped' }
}
& $py -I -B quotation_scores.py
```

Use all three seeds, both courses and all three GIFTBOX families with their signed earlier restarts.

## First comparison

The first large ordinary writer confirmed both records in fresh processes. Even when a page was inspected, the first predicted piece rarely supported what was shown strongly enough to be repeated.

| Starts | Seen | Passed spelling | Denied | Previous | Revised | Older permission | Random choice expectation | Old harm → new harm | Lost repairs | Worlds with acknowledgements before → after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chosen | 268 | 8 | 233 | 247 | 241 | 217 | 237.5 | 42 → 0 | 48 | 0 → 3 |
| Supplied | 284 | 2 | 219 | 238 | 221 | 198 | 221 | 42 → 0 | 59 | 1 → 3 |

Answers out of 576. Worlds out of 96. Neither record passed. Every recorded case where looking displaced a correct answer was protected. Even more useful repairs disappeared. A whole start needs all four variants of a world. Both remained zero of 24. [CASEBOOK](CASEBOOK.md) estimates how much any selector restricted to those two answers could possibly rescue. Other fits pending.
