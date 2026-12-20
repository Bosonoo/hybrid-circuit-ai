# How much of the question can still reach the answer?

The one-read [DAYBOOK](DAYBOOK.md) development circuit remembered the job in 12 out of 12 trials on seed 1, yet often lost the name by the end. Each conversation includes a correction and a hypothetical alternative, tested on two copies of the same unfinished history. Was the first question simply too old?

## Intervention

Keep the same trained 52M one-read SPINDLE weights. The rolling bank uses a 64-value address, 32 preceding-contact signals and 96 fixed voltage signs that identify a word piece. It stores only contacts from the owner. Increasing from 32 rows to 128 adds 18,432 live numbers. All three conditions keep the existing 6,144 RIVET conductances and its learned update. The construction supplies the speaker signal, reset, tokenizer, signed code and mechanism for retaining recent entries.

| Condition | Rows present | Maximum readable rows | Purpose |
|---|---|---|---|
| Native | 32 | 32 | Original behaviour |
| Masked | 128 | 32 | Same address computation as full with old rows disconnected |
| Full | 128 | 128 | One change to active capacity |

Both 128-row versions compute ages, coincidence and conductance on the same shapes. The [age mask](loft_cell.py) uses only arrival order and occupancy. The experiment checks the exact surviving code after every reply and restores a numerical snapshot at the point where intentions diverge. If any masked reply differs from the original, the corresponding panel cannot support the improvement claim. Include all panels anyway. When requesting references, the SPINDLE bare 52M, 5M circuit and similarly sized residual GRU receive the same inputs and use their own weights. The residual GRU is a small-model reference.

The [assignment](loft_cases.py) includes twelve previous development visits and twelve recombinations with a separate set of names, professions and objects. They share wording. The transfer topic control drops a final full stop to fit the 72-character limit. The three teaching streams contained no exact match to any of the 124 normalised prompts. That is a limited contamination check. It does not exclude individual words, shared phrases, prior sources or direct lessons of the same kind.

The [examiner](loft_run.py) passes the [original sampling policy](daybook_cell.py) the current message and its previous numerical state, without targets or an indication of what to do. The temperature is always .60. The submitted draft and each answer are generated freely. The [scorer](loft_scores.py) evaluates names at the last turn, both choices on each branch, the job, topic, ability to wait and ask, draft and full visit. Original interactive results are checked separately. This diagnostic uses the direct symbol input, without moving a mouse. It cannot establish reading from the screen or retention after a reboot.

See the [registered thresholds and preparation failures](LEDGER.md). The implementation also caught an incorrect check on frozen parameters. The weights are always fixed. The tests cover active rows, a reset, chunks, single ticks, exact sharing, numerical tolerances and preserved response choices. Raw prompts from outside the simulator, private outputs and weights stay outside the repository.

## Reproduction

From the V2 directory, set `$h` to the private experimental root and `$py` to the experiment interpreter. This requires all four verified SPINDLE fits per seed. An existing receipt is checked and a different one rejected.

```powershell
& $py -B -m unittest test_loft
& $py -I -B -u loft_check.py $h
foreach ($i in 1,2,3) {
  foreach ($a in 'native','masked','full','large','small','residual') {
    & $py -I -B -u loft_run.py $h $a $i familiar transfer
  }
}
& $py -I -B loft_scores.py
```

The course audit, settings, per-seed turn tables, visits and complete comparisons are emitted under `metrics/loft_*` as their inputs arrive. A count in the visit file can precede the result of the comparison.

## First four comparisons

[Complete comparisons](metrics/loft_decisions.csv) use two name checks per visit. The 32-row mask gave identical answers to native. With the older rows connected, familiar names went from 14 to 19 and 13 to 18 out of 24 on the first two seeds. Complete visits rose from 4 to 7 and 5 to 7 of 12. On transfer the name counts changed from 16 to 17 and 12 to 16. Complete visits changed from 2 to 2 and 2 to 5. The first transfer comparison failed, including one lost switch. The second passed. This does not justify general adoption. The third seed is pending in this cut.
