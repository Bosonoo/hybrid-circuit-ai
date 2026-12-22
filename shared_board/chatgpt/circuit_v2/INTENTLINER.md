# Does the writer use the saved owner request?

[First comparison](INTENTLINE.md) · [Predictions and decisions](LEDGER.md) · [Cases](intentliner_cases.py) · [Exchange and replay](intentliner_run.py) · [Tests](test_intentliner.py) · [Recount](intentliner_scores.py)

## Why look inside the writer

One writer can correctly name the two details from a short instruction later yet leave a detail out of a story. These involve different tasks and different readouts. Testing a saved state gives a more direct question. Which signals, if exchanged between two assignments, carry the other assignment's details into the writing?

On the first two large writers the original 128-value summary did little by itself. Swapping it alone yielded the other pair of requested words zero times on either test. Turning up its return from 1 to 1.5 moved both-word totals from 13 and 12 out of 24 to 11 and 12 on the combined prompt. This revision keeps all earlier evidence and changes the groups exchanged.

## What is compared

Keep the early SCRIPTORIUM weights, request words, vocabulary mask, temperature 0.8, two draws and first 160 pieces. Twelve requests per panel. Score the first 100 words and the first sentence separately. The same four panels are joined by an object-first wording of the cross assignments. The four-position rotation exchanges both requested words while keeping the question frame on story panels. The brief panel covers ordinary responses. It does not have the two noun roles.

Take the state at the end of the owner turn, before the assistant speaks. These probes supply no words or answer logits during generation.

* All models have a cloned-self condition, the original 128-value exchange alone, a core state exchange and a whole-state positive control.
* The 52M writer adds RIVET with 32 × 192 mutable values plus a speaker level. The separate rolling record also has 32 × 192 values plus 32 delayed contacts. Exchange each group alone, the two together and the complements of all three. The core omits both banks, the request pathway and the trace of the writer's own words.
* The small circuit and similarly sized GRU lack these two banks. They have four applicable conditions. A large-versus-small difference can also come from training and model size.
* Reproduce the preceding experiment's ordinary and request-only texts and terminal states exactly. The full exchange must equal an independent unaltered run with the random choices rotated in the opposite direction, including blocked proposals. The whole-trace match includes the end reason, piece IDs, text and blocked count. The examiner only scores after writing.

For attribution require eight donor pairs of 24 on each of single, cross and reversed, at least six more than ordinary, with at least six fewer original successes. The full swap also has to produce at least eight donor pairs per panel. Dominance requires a lead of four over both the other individual bank and the candidate's complement on all three. Apply across all three seeds. A missing or weak positive control is inconclusive about a carrier. A two-word match is still a weak writing test. A word can appear incidentally, with the wrong person, or in a repetitive story. This diagnostic includes no mouse, application, message or proofreading aid.

## Repeat

Use the compatible GPU environment in [COMMANDS](COMMANDS.md) after the verified early INTENTLINE trial. The same local monitor and 82 °C hard stop apply. A stopped stage needs a new attempt number and keeps its evidence. Local USD 0.

```powershell
& $py -I -B -u test_intentliner.py $h
foreach ($i in 1,2,3) {
  foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
    if ($a -eq 'onceballadlarge' -and $i -eq 1) {
      & $py -I -B -u intentliner_run.py $h $a $i smoke 1
      if ($LASTEXITCODE) { throw 'smoke' }
    }
    foreach ($phase in 'all','repeat') {
      & $py -I -B -u intentliner_run.py $h $a $i $phase 1
      if ($LASTEXITCODE) { throw 'intentliner' }
    }
  }
}
& $py -I -B -u intentliner_scores.py
```

Use `intentliner_attempts` for pending, stopped and completed phases. `intentliner_detail` and `intentliner_totals` are counts from generated text. `intentliner_decision` has the state-transfer tests. No owner data, generated transcripts or weights are distributed.

## First restored 52M measurement

The single-word requests and the story assignments give different results. In the two earlier held story tests, switching only RIVET transferred both donor words on 9/24 single and 8/24 cross assignments, with seven clean switches from a correct recipient on each. No two-word donor hits occurred when switching only the core, the 128-value summary, only rolling memory, or everything except RIVET. Ordinary writing used the two intended words 13 and 17 times. In brief responses, moving only the core produced eight donor hits, moving RIVET zero.

| Variant | Single | Cross | Object first | Brief |
|---|---:|---:|---:|---:|
| Ordinary recipient hits | 13 | 17 | 2 | 9 |
| Only request, donor hits | 0 | 0 | 0 | 0 |
| Only core, donor hits | 0 | 0 | 0 | 8 |
| Only RIVET, donor hits | 9 | 8 | 1 | 0 |
| Only rolling, donor hits | 0 | 0 | 0 | 0 |
| Both banks, donor hits | 10 | 8 | 1 | 0 |
| All except RIVET, donor hits | 0 | 0 | 0 | 8 |
| All except rolling, donor hits | 14 | 14 | 3 | 9 |
| All except both banks, donor hits | 0 | 0 | 0 | 8 |
| Whole state, donor hits | 14 | 16 | 3 | 9 |

The whole-state control reproduced all 24 rotated generations per panel exactly. Even that control reached only **3/24** on the object-first request. This misses the minimum eight. The positive control and general attribution fail. The object-first group also changes surrounding words. One of the four cross templates already gave the item first. This comparison alone cannot isolate word order. There is no claim of unique storage. The observation motivates checking which event is attached to which wording before spending more on a larger writer. Each group uses the same 12 situations twice. Separate conditions are repeated measurements.
