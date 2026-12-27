# ORDERNOTE • when does more information hide the answer?

Move the facts about the two people to the front or the back of each [FIELDKIT](FIELDKIT.md) problem. Keep the question, model, words, token counts and correct role fixed. Compare with the original short descriptions and with equally long sentences about ordinary furniture. No new model or auxiliary input. This is a frozen probe before grading the story itself. [Registration, thresholds, corrections and predictions](LEDGER.md).

## First replay

|Seed 1, paired situations|Name /96|Both people correct /48|Device /96|Silence /96|
|---|---:|---:|---:|---:|
|Original short account|92|44|0|96|
|Original mixed order|33|9|6|95|
|Names first, then tool functions|87|39|2|95|
|Tool functions, then names|10|0|8|88|
|Names first, then filler|88|40|0|76|
|Filler, then names|40|2|0|90|

On the same 96 requests with name and tool facts reversed, putting the name first repaired 77 answers and spoiled zero. With unrelated filler of exactly the same number of pieces, 50 repaired and two spoiled. The tool explanations cost an additional 30 name answers in the late position, none gained. On the original short accounts the task was much easier. All action verb and result replies failed. The filler describes furniture using two sentences instead of the tool descriptions' four. Token count and position are controlled. Topic, sentence count and difficulty differ. Form effects in these twelve simulated situations cannot establish how the writer would respond to a much longer conversation. The other two seeds remain necessary.

## Check the result

* [Measures](metrics/ordernote_summary_001.csv) · [Matched comparisons](metrics/ordernote_changes_001.csv) · [Decisions by seed](metrics/ordernote_decisions_001.csv). All scores require free output and an end. The trials are 12 contexts × two assignments × two working devices × two mechanism permutations, repeated across layouts and seeds. The two permutations produce the same words on the short and filler controls. That makes 48 distinct short accounts. They still share underlying scenes. No new independent sample from asking more than one question.
* From a frozen post-account state ask for person, tool, verb, result and silence independently. No story prompt or earlier answer in this exam. A group of two requires correct output under both owner assignments with the rest fixed. Verify the model from the [PILOTLIGHT](PILOTLIGHT.md) and FIELDKIT proofs, then the exact earlier starts and direct answers under both original conditions and fresh process reversal. Only hashes, counts and controlled source code go into the project.
* From this folder, use the signed local INPUTS and private TRIALS directory. Add port after 2 and 3 on the read command for equivalent STORYPORT returns. After completed new trials regenerate the FIELDKIT tables before the public check.

    python -I -B ordernote_cases.py INPUTS
    python -I -B ordernote_read.py INPUTS TRIALS 1
    python -I -B ordernote_scores.py INPUTS TRIALS
    python -I -B test_ordernote_public.py

## Seed 2 • same frozen comparison

The early vs late placement of the same role clauses produced 91 vs 52 correct people out of 96. Both answers in the 48 opposing pairs were correct 45 vs 10 times. This is 39 repairs and no spoils, compared with 77 repairs and no spoils on seed 1. Replacing the device explanations by equal-length unrelated filler gave 92 vs 68 correct people (28 repairs, four spoils). Comparing late explanations with late filler repaired four and spoiled 20. The original shorter and original mixed accounts scored 88 and 64. A strong position effect recurred. The second writer gave zero correct devices, verbs or effects in all six arrangements and stayed quiet on all requested trials. No new function was learned by this frozen writer in the sense tested.
