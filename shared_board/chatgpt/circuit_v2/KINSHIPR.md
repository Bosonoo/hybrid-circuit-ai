# KINSHIPR • what lesson makes the owner clear?

[BYSTANDER](BYSTANDER.md) found many wrong answers naming a past practice partner of the person who should have been ignored. [KINSHIP](KINSHIP.md) improved transfer on some runs by mixing teams. Here we teach what should **not** change an answer using only the existing practice cases from Islands. This is a small model of assigning tools and actions. It makes no claim that a large writer uses the same strategy.

## Frozen study

[Registration](LEDGER.md) on 26 December, 21.28.59 UTC. Three starts. The two-layer circuit has 21,664 coefficients and 128 state values. The GRU has 21,920 and 64. Keep the same inputs and starts as Islands, 32,000 full batches of 288 short practice items, 27 exact batch variants, 864 supervised pieces per step, AdamW with learning rate 0.003, decay 0.2, clip 1. One CPU thread. Two new comparisons.

* **Partner** keeps the tool assignments, question and right person fixed, and changes just the irrelevant person. Every lesson has precisely one partner within its batch.
* **Order** keeps both assignments but presents the two in opposite order. The answer should likewise stay the same.

Use the ordinary next-piece loss, plus 0.025 times the average squared difference in the nine scores for who should act, centred across those nine scores for each question. Use the first answer position in each case. The question is fully available but the writer has not yet seen the first answer. The existing labels are used to pair lessons in training. No extra unroll, capacity, labels or restrictions on possible actors at test time. Same evidence and rehearsal across these two fits. The original has no extra loss.

Require at least 99% on the complete taught deck, 90% on **both** the person and event answers on each held assignment, and 70% perfect groups of sixteen replies. For the specific Partner hypothesis require 20 percentage points above Islands, 10 above Order, fewer than half the absent people of Islands on each reply type, no more than 20 fewer correct action-tool pairs and no extra ties. Require every seed. Test 1,944 answer pairs drawn from 243 groups. Also grade 234 secondary groups and 9 development groups. A first 110-step timing pilot must fit a two-hour projection with 25% plus 120 seconds. Verify a fresh fit through 110 exactly, check eight snapshots and ten restored updates then score a second time in reverse panel order. Retain failures.

## Replay

Set CIRCUIT_V2_HOME to a non-repository TRIALS path. Use the CPU Torch environment of KINSHIP. Run after the original published measurement tables are current. Repeat the fourth line using starts 2 and 3. The original fits remain unchanged.

    python -I -B kinshipr_pairs.py
    python -I -B kinshipr_run.py check
    python -I -B kinshipr_scores.py check
    python -I -B kinshipr_run.py TRIALS all 1/rc/partner 1/rc/order 1/gru/partner 1/gru/order
    python -I -B kinshipr_scores.py emit
    python -I -B kinshipr_scores.py test

[Pairing and altered-label controls](kinshipr_pairs.py) · [trainer](kinshipr_run.py) · [replay and score rules](kinshipr_scores.py).

## Start 1

All four fits reached 3,888/3,888 final practice responses. Partner and order respectively completed 959 and 949 of 1,944 unseen pairs on the circuit, 958 and 729 on the GRU. Zero complete groups on all four. The circuit's partner condition used an absent answer 978 times against 685 on order. Neither model met the registered transfer test. Both examinations agree and the public recount checked all four fits. Starts 2 and 3 are outstanding. The owner's priority is making the 52M instruction model work and this comparison is a secondary control.
