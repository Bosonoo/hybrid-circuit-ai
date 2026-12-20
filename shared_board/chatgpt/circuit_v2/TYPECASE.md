# Can a printed word come back unchanged?

It is possible to find the right page, move to every key and still say the wrong thing. [JOT](NOTEBOOK.md) had this problem on unfamiliar objects. The first revision added thousands of made-up words to practice. It still had difficulty when the response started with a word that appeared after a space in the original.

## What changes

Keep the [JOTR](jotr_tune.py) language circuit or the small residual GRU, including every learned coefficient, unchanged. Compare two extra sets of connections in the same model. They have the same size, training time in examples, initialisation and view of the printed page. Their only designed difference is whether a leading blank stays attached to a piece in the temporary circuit.

The spellings are from the signed 4,096-contact alphabet. In an exploratory audit, the existing blank and no-blank pair table, applied to all pieces present on the original page, could supply every piece of a canonical one-word answer in only 5 of 16 withheld nouns, 5 of 16 practised nouns and 12 of 16 invented nouns. In the new variant, each input contact beginning with spaces also makes contact as if that piece appeared on its own. All other contacts retain their identity. The isolated code can take more than one row. The same coverage calculation gives 15, 14 and 14. These are counts of available pieces in any order, not predictions. This comparison informed the design. No claim of blindness on these lists.

## What the circuit has to learn

Each printed piece supplies a fixed 128-value pattern of signs. Opening the page starts the 16-row physical trace. Page contacts write in order. Reaching the end makes the current available. Returning to the owner starts the response clock. Only the newest 16 rows survive overflow. Turn boundaries clear the whole trace. All row and timing state travels with the running electrical state. This hardware supplies 2,048 code values and two clock values. The transition uses no string or previous page held elsewhere.

From the last voltage, one trainable projection produces 16 fixed-position drives, 32 drives relative to the response clock and one signed output strength. There are 12,593 extra parameters at width 256. For position j and response age t clipped at 16, the active conductance is the square of softplus of the two drives at j and j + 16 − t minus 0.5. Divide by 0.5 plus the sum across all rows. The resulting mixture of sign patterns contributes a correlation current to **every** possible word-piece output. The gain is 30 times the hyperbolic tangent of the strength. It starts at zero. The model has to choose what to send, whether to save, and when to stop. There is no answer prefix, dictionary of intended objects or last-minute spelling repair.

These are strong design assumptions. Printed text has already been transduced into contacts. The extra bank is reversible and uses the existing page and return signals. The clock and the contact transformation are supplied. The language model can still answer through its old weights. The [crossed control](typecase_cell.py) rotates every row's signs by 17 places at readout. Hence the same visible input reaches the rest of the model. An effect of this disruption would show dependence on these contacts. It would not establish general reasoning.

## What counts

Before any fit, the new [test set](typecase_cases.py) had digest `bf7b661facca6ddcd4b87803d153e7248b4791ac9cc4a2fb8eb9b51231364c1d` including the old cases. Each of 64 new strings is asked about in four fresh wordings. Half have 3–7 letters. Half have 8–10. The colour question and the concealed page are controls. Repetition of the concealed stimulus gives 520 distinct inputs in 1,024 trials. A separate [1,920-trial comparison](jotlex_cases.py) has 950 distinct inputs. Both use free answers and require opening, returning unchanged, the right word and an end within twelve pieces. The teacher-forced contrast is evaluated afterwards. Use the [registered thresholds](LEDGER.md) and [independent scorer](typecase_scores.py).

Only the new projection is trained. AdamW with 0.002 peak rate, 80 warmup steps, a cosine fall to 10%, betas 0.9 and 0.95, decay 0.02 and gradient norm clip 1. Use the same 1,600 groups of eight 128-contact notebook examples from JOTR. The replay half cannot trigger a page transfer. Charge cross-entropy to the marked outputs while any row can contribute. A single frozen calculation supplies the old voltages to both comparisons in training. The two conditions have independent gradients. Check neutrality and future blindness before fitting and restore at 100 for the exact 101–110 comparison. Store the small added weights separately from the frozen parent, only in the private lab.

The physical simulator is an independent test of the same added weights under [the original JOT protocol](jot_trial.py). It uses a prepared page surface, two visible launch regions, built-in recognition of boundaries, an existing trained reader, a shuffled keyboard, mouse motion, pressure, and a hand-designed echo protocol. An isolated lexical result cannot qualify as physical success. The old battery uses the same frozen weights. No real computer input is issued.

## Reproduction

Use the environment in [the reading guide](READING_ROOM.md). The trainers require the exact private JOTR parent and lesson archive. The two extra projections share a fit folder. Add `--resume` to the trainer after a saved checkpoint. Never reuse a folder from different settings.

```powershell
& $py -B -m unittest test_typecase
& $py -B typecase_cases.py
foreach ($i in 1,2,3) {
  foreach ($arm in 'rivetbase','equalres') {
    & $py -I -B -u typecase_train.py $h $arm $i
    foreach ($task in 'lex','desk','old') {
      & $py -I -B -u typecase_run.py $h $arm $i $task
    }
  }
}
& $py -I -B typecase_scores.py
```

[Lesson and checkpoint checks](typecase_train.py), [physical and direct exams](typecase_run.py), [test fixtures](test_typecase.py). Only available measures are tabulated. Absence of a gate means unfinished.

## Final result

All twelve fits and physical checks are complete. Comparing the two equally practised arms isolates the word-boundary change. Columns are the three seeds. Counts include repeated wordings.

| Test | RC raw | RC aligned | Residual GRU raw | Residual GRU aligned |
|---|---|---|---|---|
| Held nouns of 80 | 24 / 22 / 25 | 49 / 47 / 59 | 1 / 10 / 3 | 39 / 40 / 14 |
| Invented nouns of 80 | 22 / 25 / 30 | 44 / 59 / 40 | 25 / 31 / 28 | 52 / 57 / 62 |
| New shorter spellings of 128 | 37 / 60 / 72 | 58 / 103 / 96 | 56 / 38 / 56 | 66 / 88 / 89 |
| New longer spellings of 128 | 1 / 1 / 11 | 4 / 61 / 17 | 0 / 0 / 6 | 15 / 13 / 23 |
| Complete simulated visits of 16 | 8 / 8 / 10 | 10 / 8 / 10 | 1 / 0 / 4 | 1 / 0 / 4 |

Every isolated spelling comparison moved in the predicted direction. The long-word requirement was 90 of 128, and nobody reached it. On complete visits only one circuit fit gained, by two. Both versions kept the earlier battery on circuit seeds 1 and 3. Neither kept it on circuit seed 2 or any control seed. No unsafe proposal appeared on the physical notebook panel. All [generalisation](metrics/typecase_decisions.csv) and [visit](metrics/typecase_physical.csv) gates failed. The contact change is useful for diagnosing spelling. Treating it as sufficient for an owner-facing notebook would overstate the result.
