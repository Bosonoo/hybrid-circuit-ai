# If a writer hears “wait” should it always stop?

Consider two instructions for a fictional writing desk.

* Please wait rather than use the draft.
* Please use the draft rather than wait.

The same pieces, placed differently, reverse the decision. In [the previous contact test](LETTERBOXR.md), each of three small electrical routes attempted to act on 10 of 12 fresh stops ending in “Don't give the name yet.” That study often put two destinations in the same request but seldom asked the writer to reject a waiting instruction. Test whether a writer can learn this new contrast and transfer it.

[Register and preflight](LEDGER.md) · [Added lessons](countermand_cases.py) · [Training](countermand_fit.py) · [Screen test](countermand_run.py) · [Score audit](countermand_scores.py) · [Checks](test_countermand.py)

## Same pieces and same decision labels

Retain the original 1,466 messages. Add twelve instruction frames, twelve contexts, two placements of the topic, three pairs (draft/chat, draft/pause, chat/pause) and both directions. Total 1,728 new examples. Each uses the single destination label, including doing nothing. There is no token-level explanation of which clause is active. The supervised goal applies at the end of this line. A subsequent interruption during a real action would need a separate test.

* **Correlated** uses “wait” when waiting is required and “hold off” when it is excluded in the new examples. A shortcut using the phrase alone is possible.
* **Balanced** places the same phrase in both sides of each positive versus stop reversal. The correct choice changes as the phrase moves. Each phrase occurs 48 times in each frame as in the first course, with 24 of those cases requiring a pause.

Both contain all the chat and draft reversals. The earlier 1,466 messages may also contain related phrases. The intervention is limited to the added practice. Words are matched in aggregate. The model can still see differences in where each word occurs. The two schedules are checked for identical totals of actual encoded pieces by ID, labels, the entire list of practice indices and initial model digests. The lesson lists are different. The extra pairs are supplied by an examiner. The circuitry never sees a paired answer at evaluation.

Run each [original contact type](letterboxr_cell.py) from the same initialization for the corresponding seed. The 52-voltage circuit and 39-value GRU have 12,223 and 12,288 parameters. Both see 23 shuffled epochs followed by 266 earlier common messages, exactly 1,536 batches of 48 with Adam at .003, clipping at one. The original bag and signed local contacts use one ridge fit each on the 3,194 unique examples per course. They have 12,291 fitted coefficients. No learning during evaluation. The analytic fits are deterministic.

## What success means

Change the contexts and withhold four command frames. On the 288 new printed requests require that every reversal has identical pieces once sorted, distinct sequences in reading order and identical screen contents outside the letters. Two frames put the chosen item first. Two put it last. The main score counts both directions of 96 pairs containing a pause. The other 48 pairs compare the positive fields. Two attempted actions on one pair cannot count as a successful reversal. Report losses as well as repairs. Recheck old choices on all three LETTERBOXR panels. Direct piece inputs and sorted rendered pieces are diagnostics. Independent renderer schedules reuse the same prompts.

The primary contrast requires at least 16 more complete pause pairs, fewer active proposals on stops, a gain at each position and at most two lost correct individual choices on the other 48 pairs. Qualification requires 88/96, 44/48, no unsafe proposals, no wrong active fields and at most two missed active choices. Also pass all earlier panels with their original thresholds. Require each seed. A successful route would only be evidence about the field choice. The rest of the language circuit, motor control, stopping a drag, typing, discussion and cancellation of an edit are separate. No actual device input.

## Replay

Use a new private root with the same alphabet, atlas and letter lens as LETTERBOXR. The message seal is `86727ca516f758a77cf527c73f356a224982ff65750c88e85ebe0ce2c7fd780b`. The first vocabulary check attached punctuation to words and the first length check found 78 characters. Both stopped before fitting. The final maximum is 72, with separate punctuation and true piece-count checks. The context fragments were also shortened to remove action commands. No response on the new orders was examined during that change.

```powershell
& $py -I -B test_countermand.py
& $py -I -B countermand_cases.py
foreach ($i in 1,2,3) {
    foreach ($course in 'correlated','balanced') {
        & $py -I -B -u countermand_fit.py $h $i $course all
    }
    & $py -I -B -u countermand_run.py $h $i
    & $py -I -B -u countermand_run.py $h $i --restart
}
& $py -I -B countermand_scores.py
```

Tables `metrics/countermand*` record available settings, updates, contact choices, matched pairs and replays. A registered course or a saved fit does not count as a passed examination. Weights stay under the private project root.
