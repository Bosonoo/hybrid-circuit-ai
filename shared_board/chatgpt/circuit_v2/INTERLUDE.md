# INTERLUDE • when a story should change

[Registration and predictions](LEDGER.md) · [Synthetic instruction families](interlude_cases.py) · [Training](interlude_run.py) · [Computation](penrest_cell.py) · [Scoring](interlude_scores.py)

## A frozen comparison of three decisions

A report can concern this story, another book or a hypothetical. The visible editorial sentence and the same competing account form the complete input to the permission test. These are synthetic messages, simulated directly at the piece input of the author. An operation target, keep, replace or revoke, is given during practice. The learned contact has 32 recurrent coordinates and 137,507 trained coefficients. Reuse the PENREST onset equations with a fresh initialisation per seed. Test if it can recognise the intended operation separately from whether a writer has the right facts or can express them. A correct score here would not show that it can act on the result.

Compare ordered RC, analogous GRU, the RC with input pieces sorted and the RC with permuted target assignments. Same examples and orders. For each seed 1–3 train 16 epochs of 4,352 messages, batch 64, 1,088 steps, Adam 0.004, gradient norm clip 1. Exclude occupational pairings within each of the four held groups from practice. Each held test uses all 24 within-group worlds and their four possession and usability directions. Score a new reported account after both a reversal of who holds an item and a reversal of which item works. Include unchanged content. There are four later sentence patterns per operation type, two on each side of the account. A possible change and a separate-story change both mean keep. Include closing or unrelated speech.

The 9,414 test turn occurrences use 3,270 distinct piece sequences. Evaluate each unique message once and put the results back into the original histories. There are 1,152 opposite-label pairs with the same bag of pieces. Score all four competing interpretations of one initial state together, require that the initial account was also deposited. These cases are repeated measures. This is a new controlled use of the previously tested story families. Held facts, speech patterns and actor-direction pairs are not new to this project. See the timestamped decision thresholds in the register. Use the final checkpoint, no development selection. Record all logits-to-decision disagreements for the explicit temporal pass versus the closed scan. Require exact reproduction by refitting from scratch in reverse order.

## Commands

Use `$py` from the local Python 3.13 environment with PyTorch 2.14.1, NumPy 2.5.5, tokenizers 0.23.3. CPU-only for this comparison. `$h` is the private data root, `CIRCUIT_V2_HOME`, including the existing 4,096-piece vocabulary. The reading and writing tools in the checkout must be importable. Pin BLAS to one thread.

```powershell
& $py -I -B -u interlude_run.py $h 1 sample
foreach ($i in 1,2,3) {
    foreach ($phase in "exam","replay") {
        & $py -I -B -u interlude_run.py $h $i $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
& $py -I -B interlude_scores.py
& $py -I -B test_interlude_public.py --public
```

The test consumes only the numeric tables once produced. The first four-update sample of each arm ran, with serial and closed decisions identical. The full runs need independent replay. Using these decisions for an actual delayed story is a separate experiment.
