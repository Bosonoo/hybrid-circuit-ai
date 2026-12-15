# One pulse per word

The first [cascade](CASCADE.md) received a symbol and a colour in
one short pulse. That is a substantial gift. In [CW1](pass_marks_CW1.txt)
the same circuit receives a sentence one word at a time. With punctuation
included, this is four separate events for "Rinelo chose green."
A second person can pick green too. A correction can replace it.
The last question can mention someone entirely new.

## The one change to practice

[CW1R](pass_marks_CW1R.txt) uses the original weights before
training. Its O control lengthens the original lessons to 28,800
steps with the matching cosine schedule. R uses those same first
3,000 steps. Then one in twelve stories has one person, two in
twelve have two and the rest have three. Three in four have one
edit. One in three have a delay chosen uniformly from one to
twelve ticks before asking. From step 6,001 a quarter have one
earlier question and a quarter have two. Three silent ticks follow
each one, with no answer or loss provided on these earlier questions.
A quarter of the time a question names the unmentioned person.
Unconstrained independent colours as before. All model variants
get exactly these same examples. The target is the final answer.

[All new lessons](word_repeat.py) · [Unseen sentences](word_again.py).
An extra 16,128 names appear in the fresh set. Each test is marked
separately, including the old endpoints on the new material. Both
input streams and starting weights are checked. The private original
initial values are under `~/Documents/data/chatgpt-v1/round2/native`.
See [the two builds](results/CADx/initial.txt) for why we check this.

## Where the information goes

Each word gets 27 signs from a fixed hash of its lower-case spelling.
Divide by the square root of 27. Identical words give identical
voltages. This treats green, a comma and an invented name in the
same way. We exclude hash collisions in this test. No marker tells
the circuit which words are names. It can learn to recognize words
it has seen often. It has to deal with a new name by its code.
For unseen spellings these codes have no intended phonetic or
semantic similarity. This is a deliberately limited reading interface.

The model never sees the hash number, word order array, expected
answer, old colour, role, list of names or which person changed.
It sees only the signed pulses. Every step runs the same update,
including the three silent steps after a question. The examiner reads
a single word at that point. There is no decoding search or feedback
of correct answers. Humans selected the four possible replies, the
timing, vocabulary, practice grammar, tests and update equations.

* C is [the 80-node circuit](cascade_model.py) with a four-way
  readout. F has identical starting weights with fixed connections.
* G is a standard 58-unit GRU. It matches their learned size within
  2% but has much less working memory than C.
* P is a [separate GRU variant](word_voltage.py) with 80 nodes and
  their 6,400 temporary links. One factorization of rank 43 makes
  the ordinary GRU projections fit the learned parameter budget.
  For each destination add a learned gain times the product of the
  temporary matrix with tanh of three times the old state, divided
  by the square root of 80, inside the candidate's reset gate. The
  update of the temporary matrix uses the same transient rule as C,
  with the GRU candidate serving as target. P controls the amount
  of working memory, with different computation and factorization.
  An advantage over G alone would not isolate circuit physics.

## Practice and independent checks

C and F have 15,524 parameters. G has 15,374 and P has 15,645.
All use 13,200 updates with 96 examples each. Only the cross-entropy
of the single last colour or unknown. Same CA1 AdamW schedule, warm-up
240 updates, peak 0.006, cosine floor 6%, decay 0.001 and norm clip 1.
The first 900 updates alternate one and two people with the first
two statement, edit and question forms. One batch of four has a
correction. After that the chances of one, two and three people
are 1/8, 2/8 and 5/8. Half the batches have a correction. A new
person is asked about with probability 1/4. Otherwise a known
person is chosen uniformly. Positions, names and colours vary within
a batch. The number of people, phrasing and number of edits are
common to a batch. [Training language](word_sequence.py).

[Seven panels](word_trials.py) use 16,128 distinct names outside
the 32,768 possible in practice. Every unknown person is absent
from their story. For separate questions only the examiner may
fork the unmodified state. U carries it through all four questions
in a random order. There is no handling of a special turn by the
model. Only the pauses between questions separate them. For C and
A the two stories differ only in a rotation of every colour in
every statement. Compare both directed exchanges on the same text.

```sh
python -I -B word_verify.py
python -I -B word_trials.py
python -I -B word_fit.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B word_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B word_report.py --export
python -I -B audit.py CW1
```

Training and scoring can be split by name. Use CIRCUIT_WORK outside
the repository for model files. The public audit rebuilds the questions,
checks answer strings, exchange controls, initial parameter hashes and
practice agreement. Scoring also checks the private checkpoint against
its recorded final digest before loading. No language teaching shared
with the companion. No inference about general conversation from
a single-word four-way answer.
