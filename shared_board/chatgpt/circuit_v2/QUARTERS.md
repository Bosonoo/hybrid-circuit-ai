# Four permissions for one memory

## Question and mechanism

In [ROLLCALL](RECALL_TESTS.md) the larger one-read model could often rank the correct complete name above a list and still be unable to say it. This study tests damage during writing. Adaptive reading is a separate hypothesis. The model starts at the three [SPINDLE](SPINDLE.md) one-read 52M checkpoints. The [regional hand study](district_cell.py) has a separate population, inputs and outcome.

At an owner contact the 32 rows of RIVET already have learned write rates. The previous key and current content form a proposed deposit. Write strength in row i is

```text
eta_i   = sigmoid(rate_i(drive) + slow_i) * eligible * permission_group(i)
W'_i    = (1 - eta_i * abs(key_i)) * W_i + eta_i * key_i * value
```

All 32 by 192 signed values remain. All arms also retain the full existing 32 by 192 rolling record, including its reversibly coded owner pieces, and use the same speaker latch and boundary convention. No change to the learned context layers or existing rolling record. Each new permission is `min(1, 2 sigmoid(z))`, with the left derivative of 0.5 at 0. The original zero-derivative implementation in a preliminary test could never learn the new projection. See the implementation note in the ledger.

| Route | Additional permission | Effective active coefficients |
|---|---|---:|
| Parent | No further training | 0 |
| Row | One on every row | 62,752 |
| Common | Mean of four logits feeds one common permission | 63,392 |
| Four | Each logit controls eight consecutive rows | 65,312 |
| Near | Each logit also receives a quarter of the tanh of its preceding neighbour, in a ring | 65,312 |

The [cell](quarters_cell.py) holds one model at a time during each exam. Its parent has 52,037,152 coefficients. All four experimental versions allocate 52,039,712 coefficients, including the inert projection on Row. Common has tied effective degrees of freedom. A cut on Near removes the fixed neighbour term with the underlying weights unchanged. Groups still receive the full sensory drive. Only the gate communication is local. These permissions restrict deposits. Wiring alone cannot establish specialization.

## Evidence and limitations

Training uses [9,600 synthetic histories](quarters_cases.py) per seed. Only reply contacts and their end receive cross entropy. A shared frozen prefix saves training computation across paired policies. Each suffix, projection update, optimizer and gradient clipping step is independent. The first logits and state must match the parent exactly. End-to-end and factored gradients agree on a non-neutral synthetic case. The first training launch checks real parent gradients. Repeat updates 101–110 from 100 and verify optimizer, parameter and loss equivalence. Each independent history starts from zero. No reset occurs between the facts, competing statement and question.

All 48 held histories use new opening statements. Sixteen concern a changed name, sixteen a job, sixteen an object. Ask four questions across separate branches per base statement. Accept an amendment, leave discussion and imagination uncommitted, and after a real correction ask about a different field. No hints or answer list. Change the position of 38–61 contacts of intervening text. In the held tests, question frames and 125 answer strings did not occur as practice questions and answers in this experiment. Prior pretraining may have exposed the vocabulary. This is a test of a new controlled fact, without unrestricted owner prose or screen interaction.

The enrolled summaries count at least 40 of 48 in each branch, 32 complete groups and at least five additional complete groups against both Row and Common for any regional gain. Require exact numerical replay from the saved state. Ablate the signed matrix at the question boundary, leaving the rolling panel intact. A fall of ten complete groups is the predicted contribution. Require the original thresholds on new words, earlier questions, risk and delayed recall. Neither a lower training loss nor a state that survives a restart proves the model can use the information. Earlier SCOPE uses the last large parent as the retention baseline. The overlapping panels are development tests. No equivalently pretrained 52M GRU exists in this comparison.

## Commands

Use a verified local SPINDLE and ROLLCALL installation. Keep `$h` outside Git. Use the project interpreter with a single CPU thread and CUDA deterministic workspace set as in [the language course](BOOKS.md). Before fitting, run the five fixture tests and initial compatibility check. Run the model variants on the same data. Partial results remain unscored wherever a required panel is unavailable.

```powershell
python -I -B quarters_cases.py $h
python -I -B test_quarters.py
python -I -B quarters_train.py $h 1 --stop 0
foreach ($i in 1,2,3) {
  python -I -B -u quarters_train.py $h $i --device cuda
  foreach ($route in 'parent','row','common','four','near') {
    python -I -B -u quarters_run.py $h $route $i
  }
}
```

On interruption use the same training command with `--resume` after a numbered save. The [trainer](quarters_train.py) exports just the replaceable parameters. The [examiner](quarters_run.py) loads and verifies the common parent. It accepts `--portion main` and `--portion previous` separately. [The verifier](quarters_scores.py) recounts private answers, checks the rolling record fingerprint across routes and reports the numerical outcomes. Exact caller and training inputs stay in the registered source files. Live voltages, checkpoints and generated replies stay private.
