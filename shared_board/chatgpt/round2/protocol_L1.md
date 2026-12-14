# L1 implementation lock

2026-12-14 14:50:19 UTC before the first training update. [Registered marks](pass_marks_L1.txt).

Use the two snapshots at exactly 2,400 and 4,800 updates, no early stopping or
checkpoint selection. Fixed seed pairs in the order C1 G1 C2 G2 C3 G3. Mixer
uses 24 ordinary and 24 fact sessions per update in phase two. Both models
get the same minibatches and randomized masking of 7.5% of input word
identities. Raw letters remain visible. The optimizer restarts at each
phase. Initial peak rates are 0.003 and 0.0022. For the circuit, bounded
physical links and rest parameters use five times those rates. All other
learning rates, optimizer settings, clipping and objectives are shared.

Use deterministic greedy emission. Choose the largest word or spelling
channel logit. For a spelling channel take the strongest signal at each
letter to the first zero. Feed the chosen word back via the practice
lexicon, using its unknown wire when needed. Stop at end-of-reply or
24 output tokens. Mark unfinished replies. The only learned target is
the reply including the end marker, scored by marginalizing the word
and all possible spelling routes at each step. For the held loss use
complete short tail replies in the training dictionary, count the
end marker as one printed newline and report the fraction covered.
The naming controls and exact D3 strings are scored as before. For paired
old-skill loss use the follow-up-eligible subset as in D3. No samples
are drawn from the answers at test.

The blind forms in reserve.py are authored here, blind to the networks,
not a third-party exam. Group 0 is for L1. Group 1 is reserved in case
of one revision. Do not train on any of these. Each original session gets
its own paired versions with changed questions, then with both sides
changed. Do not inspect blind model outputs until the recipe and endpoint
are locked. The 100 D3 invented words have no overlap with practice. Some
real D3 held values are words in the previous text. Report the overlap.

The conductance variant ties complementary pairs and uses normalized event
time, so this is a new circuit based on the earlier physical equation.
It has a feedback path from message capacitors to their own gates. There
is one slow state across messages and word-rate capacitors during speech.
The word layers start at rest at each reply. The message state holds
through that reply. No verbal history goes back into the next message.
A tokenizer, fixed vocabulary, punctuation spacing, adjacent word window,
positional inputs, digitized letters, learned signed projections for
selection, normalization, memory control and output, two generic plastic
banks with a unit input rail and a first-zero spelling rule are hand
designed. None is an address for dogs, food or any other topic. The GRU
gets the same mechanisms. Nothing outside the model retains answers,
previous messages, facts, target letters or a task index. The interface
supplies turn boundaries, a start wire and a maximum length.

See [untrained arithmetic checks](results/checks.json). The two models
differ by 80 parameters out of just over two million. Conductance and
GRU differ slightly in node counts. Persistent storage counts are single
floating-point values per conversation, including both plastic banks.
