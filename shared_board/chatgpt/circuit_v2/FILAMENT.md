# Does a detail disappear or just go unspoken?

[Registered test](LEDGER.md) · [What the answer can outrank](metrics/rollcall_names_after.csv) · [Earlier bank swaps](CROSSWIRE.md) · [Observer](filament_trace.py) · [Runner](filament_run.py) · [Checks](test_filament.py)

FILAMENT is a **frozen diagnostic**. The actor starts from the same post-SPINDLE weights and sees the same direct text as ROLLCALL. There is no picture, keyboard or extra learning in this experiment. Ask about one person, job or item, either straight away or after the user talks about something else. Compare two wordings of each of six pairs. The two members of each pair differ in just the requested detail. Keep the original examples and the separately screened new values apart. Counts include a repeated question in different words. They are development counts. Words absent from the screened streams may still have familiar pieces or appearances elsewhere.

## What the measuring instrument can see

Each RIVET contact has 32 signed rows and 192 value currents per row. At piece `s` the speaker latch and learned rates supply a 32-component rate vector. Multiplying by a signed key produces `b_s`. A row holds a fraction `h_s` of its old strength. The row is zeroed on a history boundary. The value `v_s` comes from the current lexical stimulus and related-piece wiring. The actual query `q_T` includes the learned correction and the stabilised norm.

```text
W_s = diag(h_s) W_(s-1) + b_s v_s^T
a_s = b_s * product(h_u for s < u <= T)
W_T = diag(product(h_u for 1 <= u <= T)) W_0 + sum(a_s v_s^T)
raw_T = q_T^T diag(product(h_u)) W_0 + sum((q_T dot a_s) v_s)
```

The products are component by component. The final line measures the return **before** normalisation, coupling and the last cascade layer. The observer checks the scan's actual additions and holds, and records the actual tensor reduction on the original forward pass. A separate double-precision replay checks each step. The displayed sums are also checked at the end of the account, before the question, on the first answer decision and at the first differing contact in ordinary generation. For an exact answer the latter is the stop. The observer rechecks the question with its own nonzero initial term and repeats the opening input on a nonempty history to verify the reset. Default tolerance is 0.00005 absolute for these identities. A single larger error stops the test.

* **Deposit** is the Euclidean norm of all the signed write coefficients for the requested word's pieces. **Survival** is the norm after subsequent holds divided by this norm. Initial strength for the intervention means the state at the end of the account.
* **Signed** is the sum of query projections of the surviving coefficients. **Row cancellation** measures how much signed row addition removes within each piece, weighted by absolute strength. **Piece cancellation** measures loss of vector magnitude on summing the projected values of these pieces. A zero denominator contributes zero cancellation. **Net change** is the actual raw echo norm minus that norm with these projected values omitted.
* A word includes all token offsets overlapping its letters, including any prefix space inside such a token. The matched subtraction uses the same number of other lexical contacts, nearest to the first word piece, preferring earlier pieces at equal distance. It matches count. Strength and position can differ. A contact includes punctuation. Replacing a contribution does not change what later inputs inside the original story would have deposited in a new history.

## What changes the answer

Keep every other current where it was, including the rolling bank if present. Just before the question, subtract those surviving terms, exchange them with the paired history, subtract the nearby terms instead, or put back the original terms at their pre-interruption strength. Bound the edited bank to its native range and count every clipped coefficient. Then let **all** updates run again, including writes during the question. The intervention requires the intended span and another history. It is a laboratory manipulation, never a deployed memory rule.

The 52M bodies have RIVET alone or RIVET plus the separate rolling record. Both use the same word-level intervention. The 5M plain circuit and similarly sized residual GRU lack that matrix. They supply ordinary recall controls only. No 52M GRU was fitted. Baselines must reproduce all earlier greedy answers, the exact stop and masking status and both log probabilities within 0.0001. The ordinary speaker chooses greedily among printable contacts plus stop. Correct means a terminated answer normalised like ROLLCALL. Exact surface and exact contact sequence are stricter measures. The likelihood replay uses the full 4,096-way vocabulary including the end, with correct prefixes supplied only after free generation.

## Reproduction

The local root needs the versioned alphabet, immutable lesson streams, ROLLCALL records and verified post-SPINDLE fits and predecessor receipts. Use the private development environment in the project guide. Files ending in `.npz` retain observed gates and electrical values locally. Files ending in `.private` retain actual outputs locally. Neither belongs in Git. This study does not select new training examples from the evaluation answers.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -B -m unittest test_filament
foreach ($i in 1..3) {
    foreach ($arm in 'onceballadlarge','bareballadlarge','barebriefbase','bareequalres') {
        & $py -I -B -u filament_run.py $h $arm $i
    }
}
& $py -I -B filament_scores.py
```

## First two one-read fits

[Per-condition answers](metrics/filament_answers.csv) • [Effect of editing a single contribution](metrics/filament_changes.csv) • [Strength and cancellation](metrics/filament_strength.csv) • [Numerical verification](metrics/filament_receipts.csv) • [Predictions](metrics/filament_predictions.csv)

Read each cell as **seed 1 / seed 2**, with 24 opportunities per seed. The qualifying prompt is an interruption by the user. This is an interim observation from the one-read 52M circuit on two known panels. Other bodies and all unreported conditions remain in the tables.

| Requested detail | Normal | Remove its pieces | Remove nearby pieces | Restore only its pieces |
|---|---:|---:|---:|---:|
| Familiar name | 4 / 3 | 0 / 0 | 4 / 3 | 7 / 14 |
| Familiar occupation | 1 / 9 | 2 / 3 | 2 / 9 | 6 / 9 |
| Familiar object | 4 / 0 | 2 / 0 | 4 / 0 | 7 / 2 |
| Fresh name | 2 / 0 | 0 / 0 | 3 / 0 | 8 / 7 |
| Fresh occupation | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Fresh object | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

On familiar names the median surviving signed coefficient norm at the end of the interruption was 38.1% / 47.5% of the original deposit norm. Replacing only the selected residual terms with those of the other history reduced the average guided preference margin by 24.69 / 29.54 natural log units. **My prediction of more free opposite names was wrong on both seeds.** Neither gave even one opposite name when only those contributions moved. Restoring strength undid some failures without giving the answer in the prompt. The examiner nevertheless knew exactly which contacts to restore.

We checked 31 attribute-by-deck receipts, including 19 with signed banks. The largest matrix or raw-echo error was below 0.00000048. In seed 1 the restoration clipped two entries each across the familiar and fresh object panels. None were clipped in either of the name restorations. See [the feedback test](FEEDBACK.md) for the comparison without examiner access to the stored word.

## Complete frozen experiment

All twelve bodies replayed on all six deck-by-field settings, including both small controls. Six large fits had the signed bank being dissected. The two small designs do not acquire that bank by taking part in this comparison. Prediction tests concern the large fits alone.

| 52M reader and words | Ordinary | Remove selected pieces | Remove nearby pieces | Restore selected pieces |
|---|---:|---:|---:|---:|
| One additional read, familiar names | 4 / 3 / 5 | 0 / 0 / 0 | 4 / 3 / 6 | 7 / 14 / 19 |
| One additional read, new names | 2 / 0 / 3 | 0 / 0 / 0 | 3 / 0 / 4 | 8 / 7 / 12 |
| Bare, familiar names | 6 / 5 / 9 | 0 / 0 / 0 | 6 / 5 / 9 | 11 / 16 / 20 |
| Bare, new names | 2 / 0 / 4 | 0 / 0 / 0 | 3 / 0 / 6 | 11 / 6 / 12 |

Each cell is out of 24 per seed. After a user interruption, familiar name terms in the primary one-read series retained a median 38.1%, 47.5%, 41.0% of their original coefficient norms. Restoring their original strength improved 12 to 40 correct in the 72 repeated cases. The same intervention on new names took 5 to 27, while new occupations and objects each stayed at zero. Bare results were also zero on restored new occupations, and 0 / 0 / 1 on restored new objects.

Swapping just the selected contributions changed the primary guided familiar-name margin by −24.69 / −29.54 / −31.42 natural log units. **No opposite name was freely produced on any of the six large fits.** The opposite-generation prediction failed throughout. The survival, margin, three-answer improvement and two small-gain predictions held on every primary fit. This supports investigating retention of names. It does not justify applying one rule to every kind of word. Restoration and selection still require privileged knowledge of which input pieces were relevant. See [all intervention differences](metrics/filament_changes.csv), [predictions](metrics/filament_predictions.csv) and the [independent word-opening test](ONSET.md).
