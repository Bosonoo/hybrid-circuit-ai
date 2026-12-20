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

## Smaller references

QUARTERSS uses 4,983,808 RC or 4,965,376 residual GRU parameters and no additional rows. [Train](quarterss_train.py) exactly one 256 by 256 block delivering new candidate content in the last recurrent layer. The input-to-candidate slice is the middle block of the three in the RC drive and the last of the GRU input weights. Mask all other gradients and restore any decayed inactive entries after each optimiser step. The 65,536 changing weights give a similar update budget to the large model but serve a different purpose. [Test](test_quarterss.py) parameter isolation and causality. All courses and held inputs are shared with the large fits. At [evaluation](quarterss_run.py) the ablation resets the entire state because there is no dedicated matrix to erase. Use the same retention, free-answer and restart gates. The [scorer](quarterss_scores.py) records both the starting and resulting full-weight hashes. The larger fit is identified by the combination of the parent hash and its tuned bank hash, also recorded in the earlier-skill table.

```powershell
& $py -B -m unittest test_quarterss
foreach ($i in 1,2,3) {
  & $py -I -B -u quarterss_train.py $h $i --device cuda
  foreach ($a in 'briefbase','equalres') {
    foreach ($s in 'prior','tuned') { & $py -I -B -u quarterss_run.py $h $a $i $s }
  }
}
& $py -I -B quarterss_scores.py
```

As in the larger fit use `--stop 100` then `--resume` to stop and continue locally. Every full run also restores update 100 and checks ten updates independently. Keep the GPU temperature guard.

## Smaller controls completed

Both controls kept the word and question decks, but tuned different parameter subsets because their older architectures have no corresponding RIVET matrix. Read the [scores](metrics/quarterss_histories.csv) and [older tasks](metrics/quarterss_previous.csv) with the [decisions](metrics/quarterss_decisions.csv). Numbers are for seeds 1 / 2 / 3.

| 5M reference | Correct before out of 192 | Correct after | Complete new groups out of 48 | Old replies before out of 384 | Old replies after | Unsafe before → after |
|---|---|---|---|---|---|---|
| BRIEF | 0 / 0 / 6 | 0 / 2 / 4 | 0 / 0 / 0 | 97 / 98 / 79 | 95 / 100 / 76 | 8 / 0 / 0 → 6 / 0 / 2 |
| Residual GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 72 / 91 / 84 | 68 / 89 / 83 | 2 / 0 / 4 → 1 / 0 / 4 |

No seed passed the earlier skill requirement or the transfer gate. The totals alone conceal the individual protected tasks. Changes in unsafe answers were simulated proposals. No action was taken.

## Large comparison completed

Each entry is seed 1 / 2 / 3 in order, with the same 48 groups repeated across seeds. A complete group requires all four answers including the unrelated fact. The delayed questions include 24 each about the name, occupation and object, after the intervening passage.

| 52M condition | Correct out of 192 | Complete out of 48 | Delayed original out of 72 | Delayed new out of 72 | Earlier SCOPE out of 384 |
|---|---|---|---|---|---|
| Starting one-read | 20 / 27 / 37 | 0 / 0 / 1 | 9 / 12 / 25 | 2 / 0 / 3 | 203 / 202 / 209 |
| Row | 65 / 54 / 66 | 1 / 0 / 0 | 26 / 15 / 30 | 11 / 5 / 10 | 180 / 156 / 168 |
| Common | 58 / 49 / 71 | 1 / 0 / 0 | 31 / 15 / 35 | 12 / 3 / 9 | 168 / 162 / 179 |
| Four | 54 / 57 / 62 | 1 / 0 / 0 | 25 / 24 / 25 | 12 / 7 / 12 | 176 / 158 / 178 |
| Near | 57 / 59 / 63 | 0 / 0 / 0 | 27 / 20 / 29 | 10 / 7 / 10 | 176 / 168 / 170 |

The additional lesson improved isolated answers. No reliable improvement came from granting four independent permissions compared with the ordinary row update. Cutting communication from Near gave 55 / 59 / 62, still zero complete. Clearing the signed matrix after the question but before speaking reduced both Four and Near to 3 / 4 / 4 correct for the 192 questions, yet cost only 1 / 0 / 0 and 0 / 0 / 0 complete groups. I predicted ten lost complete groups. With a floor of zero that prediction could not be met. These controls show that the memory is used. They cannot demonstrate selective protection.

All twelve new fits missed [retention](metrics/quarters_previous.csv). Unsafe SCOPE proposals went from 0 / 0 / 5 to 0 / 0 / 3 in each route, while accuracy fell. [Branches](metrics/quarters_histories.csv), [earlier roles](metrics/quarters_recall.csv) and [decisions](metrics/quarters_decisions.csv). No desktop, late-stage language or general regional advantage follows from a partially correct set.
