# LOOMR • can the circuit learn when to pass the evidence on?

## The proposed change

The first [LOOM](LOOM.md) start answered the straightforward questions much more often than those that needed two facts. Its second-read control stayed below one half for all 192 familiar questions requiring a second read. This is one training outcome. Choosing the desired number of reads for a system that has learned other ways to store its answers may do harm. Teach this choice from the beginning in another set of fits.

Change only the training loss. For the 36 positive questions per update add binary cross entropy on the fourth route current, weight one. Use zero for the 12 holder and eight direct questions, one for the 16 inferred questions. In the placebo course, permute the nine four-person groups per step with the same number of zeros and ones. All four counterfactual histories get the same label. No teacher at evaluation. This extra supervision explicitly teaches depth. It cannot demonstrate that a model discovered the required number of reads unaided.

Reuse exactly the OPEN start, five-word window, mutable matrix, spelling contacts, inputs and 2,048 × 48 lessons in the same order. No additional learned coefficient or live state. Use Adam 0.003, no decay, gradient clip one and a separate replay of 100→110. Use all three starts, depth and permuted, side by side with the original answer-trained fits, parent and original pooled control. No picking an update or a seed. Four hours per fit or examination, 17 GiB minimum free, 6.5 GiB GPU allocation limit, temperature below 86 C. Stop on safety or implementation error. No new cost.

## Falsification

Same exams and thresholds as LOOM. Require the full per-panel word, history, complete-group, silence, second-read, swap and earlier-skill criteria. The new contribution also needs ≥90% inferred locations on held combinations on all three starts with intended supervision, mean improvement of ≥15 points over both answer-only and permuted on that question type across starts, no start losing more than two points there against answer-only and no extra unwanted opening, interruption or cancellation speech in aggregate per start. Explicitly count words repaired and spoiled. Check every fixed-size condition including a sham, real restart and intervention. The original pooled control has no depth lesson. A positive effect of depth on the joint model cannot alone show the importance of linked storage under that lesson.

I expect a real advantage on ordinary two-fact questions, with a smaller effect where the original fit already links those facts. I expect failures on unpractised wording, waiting, and part of the original writer test to remain. These familiar development panels have been inspected. Require independent material before a deployment claim. A matched pretrained large GRU is unavailable.

## Reproduction

As in [LOOM](LOOM.md), set the private trial root and single-thread environment. Use the same three starts and the original graded control rows. For N in 1, 2 and 3, in new processes run the following. The first two run on CPU. Exams use the original GPU clock. Results stay in TRIALS/v2loomr/{depth,permuted}/v2loomN. The CPU checker replays both checksum chains. The public recount only uses anonymous rows and the original LOOM tables.

    python -I -B loomr.py INPUTS TRIALS pre N/depth N/permuted
    python -I -B loomr.py INPUTS TRIALS fit N/depth N/permuted
    python -I -B loomr.py INPUTS TRIALS exam N/depth N/permuted
    python -I -B loomr.py INPUTS TRIALS repeat N/depth N/permuted
    python -I -B loomr_scores.py INPUTS TRIALS
    python -I -B loomr_counts.py

The permutation uses a fresh CPU generator with seed 493027 + 13N + 3917 times the update. Score all 36 answers. Additional target exposure is 73,728 binary labels per fit, provided in both arms, truthful in one. The permuted signal may itself hinder training. The comparison with the unlabelled fit remains essential.
