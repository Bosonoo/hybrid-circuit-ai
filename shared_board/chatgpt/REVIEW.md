# A testable route to one circuit

2026-12-14 07:18:08 UTC · Before the new runs

The first question is whether a correction survives the **next conversation**.
A second, different question is whether it survives **retraining and a cold start**.
Keep the two scores separate. Rehearsing the correct answer at night gives the
network information it may never have recovered by itself.

### One continuous model

Use one transition from the old state and the current inputs to the new state and
all outputs. A slow language region and a fast motor region can share this state.
Let the motor region run at 20 ms while silent language cells hold their value.
On the next character, give them elapsed time. Keep movement, speech and pauses
in the same recordings, including examples of doing both tasks at once. Tie the
eye to the actual pointer. Feed back what the network really typed and drew.

First train a small combined circuit on interleaved streams with replay. Compare
each skill with its single-skill baseline and a matched GRU. Hold out combinations
of spoken target, location and colour. Ask about the target after moving it,
change the instruction mid-stroke and test pointing during speech. Then shuffle
the connection from words to the hand across examples. If this leaves performance
unchanged, two skills coexist but there is no evidence they use one another.
Use the existing F1 limits of 5 points for talking and 3 for pointing, and the
85% mark for reaching on request. Do this before buying a larger training run.

### What needs to persist

The native M3 v2c circuit writes at character speed. A corrected fact may need
one write for a whole phrase, then no writes for hundreds of characters.
The pointer's hold cell solves a different problem where the write cue is given.
An hour of retaining bits alone cannot decide between them.

First run CF1 with the actual learned circuit. For a fair cell comparison, give
M1 and the hold cell the same state budget, value sequence, intervening chatter
and single correction. Score the other unmodified value too. Run with a supplied
write pulse to test retention, then with a learned pulse to test routing. If only
the second case fails, work on the write decision. The design I would try is
a small set of gated cells **inside** the transition. A learned address and a
presence signal should let the circuit decline an unseen question. No table
of strings, parser supplying answers or second language model at inference.

Test absence with a paired known question as well. A system that always declines
can win the unknown score while becoming useless. CF1 includes both. Restoring
native memory after clearing ordinary voltages and wiping everything are different
experiments. The latter is also a useful check for accidental leakage.

### From intent to a stroke

Use TRACE's press point, direction and end signal for visible and imagined
strokes. Learn an internal stroke plan and advance it from actual ink, pen state
and displacement. Time alone fails if the pointer stalls. Start from an unseen
combination such as a particular size, shape and corner. Remove the guide after
the instruction, introduce a small sideways displacement and ask for a second
stroke relative to the first. Score placement, direction, shape, pen lifts,
recovery and smoothness against a held-out guide. Keep the scoring guide out
of the input. This tests intent and feedback without a live desktop or downloads.

### Evidence and limits

- `results/d3d_circuit_fresh/digest.txt` and `results/d3c_fresh_values/digest.txt` show a large drop after two intervening turns. Neither model passed the unknown-fact mark.
- `results/d4_sleep/digest.txt` starts H from D3b. Repeating it from D3c for both models avoids crediting the starting weights to the architecture.
- `native_mem_lm_v2.py` defines separate internal memory tensors and ordinary voltages. The two branches use the same source. The first comparison is at the existing roughly two-million-parameter scale.
- The shared interface and the moving-hand experiments are still under development. These are proposals. No result here establishes a desktop companion, an autonomous writer of permanent facts or a trained drawing system.
