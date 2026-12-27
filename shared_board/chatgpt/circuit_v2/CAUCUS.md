# CAUCUS • can thinking ahead change the first word?

## Why this test

In [KINSHIP](KINSHIP.md) the circuit sometimes proposes a completely absent actor and goes on to say exactly the right action and tool. An ordinary response puts the name first. A private preview could let a later part of the response inform the first part while revision is still possible. This is a targeted diagnostic for an electrical workspace, with deliberately supplied wiring. It does not fit new weights, recognise text, decide when to ask a question or perform a mouse action. The 52M results remain separate.

## Before opening the frozen endpoints

Use the exact final 32,000-step Islands, Circle and Mixed fits in both recurrent families, seeds 1–3. Require matching archives and exact replication of recorded replies. Use all original independent groups (243 × 16 prompts, eight pairs per group) and all actually practised groups. Repeat in a new process with class, seed, curriculum, split, intervention and batch order reversed. Groups remain intact. The earlier outcomes are known. No thresholds selected from interventions.

**One possible return path.** While reading the six input symbols store a bounded temporary matrix M of the five adjacent pairs in the circuit’s own normalised embedding. Each link deposits the outer product of the previous unit vector with the current one, divided by five. There are 1,024 real entries and one 32-value delay. The matrix uses every adjacency, without a vocabulary mask or a test for names. It is a new inductive bias. The assignments here put a person immediately before a tool. The link reflects that format. A return signal that relies on this convention may fail in prose.

Start with the ordinary post-request state. Form a muted tentative answer with the frozen model and its own earlier choices, allowing four positions. Use the unit embedding of the last issued content symbol as q. A confident end after at least two content symbols enables the return. Form an estimate of the first symbol as r = unit(Mq), and test a second form using r minus the first provisional embedding. Use unit(0) = 0. Centre the original first logits and divide by their range, with floor 1e−6. Add the dot product of each unit output embedding with this fixed signal. Break no ties within 1e−6. Commit just one winner and run the rest of the original network from its saved state with its own revised first choice. There is no candidate shortlist, label-based correction or script for the verb or tool. This test explicitly charges an extra temporary state copy, a preview of up to four output positions, a hand-built review schedule and the matrix. Every comparison generates the actual suffix again.

## Controls

* Unchanged, exact same work with no return, strengthen the first proposal, mere presence of the six inputs, retrieve the next neighbour, use the first provisional word as key, and subtract the first proposal without a second source of evidence.
* Test the simple previous-neighbour return, the signed discrepancy, and a change of **only** the assignment matrix between matched histories exchanging the two actors. Separately replace only q from the same history asking for the opposite effect. Exchange interventions receive another state for diagnosis. Keep all other signals fixed. Score following the other actor, independently of scoring the recipient answer.
* Compare always reviewing even a one-word answer. A matched question that asks only for the actor cannot ordinarily see a later tool. Also check the rank of the correct actor in the full first logits. As an examiner-only diagnostic, count when the right actor beats the other shown person even in a failed reply. No two-name information enters inference.

## Gates and predictions

Report exact short and whole event answers including the stop, both in the same visit, complete sets of eight, absent proposals, repairs, spoils, original-only and donor-only responses among actually revised event trials. Compare on the same underlying visits. For a useful diagnostic the simple reverse return must lift events by at least 20 percentage points on Islands and Circle on every circuit seed over ordinary and by at least 10 over each of presence, next-neighbour and strengthening the first choice. No greater than one point loss on either practised answer type or on Mixed. Demand at least 70% donor-first responses after exchanging the matrix on eligible independent event trials. For the added subtraction to be useful, require five further event points on both harder courses without increasing spoiled counts on any circuit seed. For companion relevance require at least 15 points more visits with **both** replies on each hard course. Failure of one gate cannot be cured by success on another.

I predict improvement on event actions, a strong effect from changing assignments, no reliable advantage of subtraction and a failed both-answers gate. The GRU should benefit too. An upper score for artificially predictable adjacency cannot establish a general reasoning mechanism. To challenge a positive result change the syntax, remove the hard-wired direction, learn the internal routing and test earlier speech. Local CPU only, no rental, no live output. Two hours per pass, 17 GiB free on the trial volume. Keep all failed variants.

## Reproduce

Set CIRCUIT_V2_HOME to the absolute private TRIALS volume. Use the CPU environment from [KINSHIP](KINSHIP.md). All old models are read only. Use one thread with deterministic algorithms. The two acquisition processes independently build their course, restore the final checkpoint, match the previous answer tapes and agree on the new outputs. The exported codes have one group of 16 responses per row. Bits 0 through 5 stand for exact whole output, correct first actor, other displayed actor, absent actor, ended, action and tool match. Keys record the correct rank in the low six bits, followed by whether it beats the other person and whether review is active. The separate tie mask records ambiguous target ranks. A donor count is the other actor being selected when the exchange was enabled. This includes unchanged errors. It requires an additional recipient comparison before claiming individual responses changed.

    python -I -B caucus.py check
    python -I -B caucus.py TRIALS exam
    python -I -B caucus.py TRIALS repeat
    python -I -B caucus_grade.py emit
    python -I -B caucus_grade.py test

The last command reconstructs the aggregate gates and paired outcomes from the published numeric flags alone. Exact model provenance and the full candidate probe need the private checkpoints. No actual application received any preview or response.

## Measured on the frozen checkpoints

Registered event test passed for the circuit. Conversation-level test failed. All 18 endpoints replayed their original answers and the independent repeat matched. Columns count complete event replies on 1,944 held visits in each seed. Entries share histories and are repeated across conditions. These are short symbolic sequences with just nine names and nine tools.

| Parent and course | Original | Previous neighbour | Both questions correct before | Both correct after |
| --- | --- | --- | --- | --- |
| Circuit Islands | 964 / 973 / 972 | 1943 / 1944 / 1940 | 936 / 972 / 972 | 957 / 972 / 972 |
| Circuit Circle | 1163 / 969 / 902 | 1941 / 1940 / 1913 | 1132 / 949 / 858 | 1174 / 961 / 907 |
| Circuit Mixed | 1944 / 1423 / 1453 | 1944 / 1895 / 1928 | 1944 / 1423 / 1447 | 1944 / 1434 / 1460 |
| GRU Islands | 1173 / 1232 / 1358 | 1909 / 1234 / 1532 | 1073 / 1225 / 1358 | 1136 / 1225 / 1363 |
| GRU Circle | 1271 / 1219 / 1380 | 1633 / 1585 / 1623 | 1261 / 1219 / 1375 | 1283 / 1239 / 1388 |
| GRU Mixed | 1944 / 1944 / 1944 | 1944 / 1944 / 1944 | 1944 / 1944 / 1944 | 1944 / 1944 / 1944 |

On Islands the circuit repaired 979 / 971 / 968 event replies and spoiled 0 / 0 / 0. On Circle it repaired 778 / 971 / 1011 and spoiled 0 / 0 / 2. Keeping the provisional draft but exchanging just the assignments made it choose the donor actor in 1932 / 1847 / 1859 Islands and 1943 / 1932 / 1904 Circle trials out of 1944. That includes unchanged other-person answers. Even where the name was wrong, the tool often provided a second way to find the right person. On the short question no later word supplied that evidence. Discrepancy subtraction failed its extra-gain test. I expected the GRU to benefit too. It sometimes did but failed the uniform event criterion in all three seeds.

The positive finding depends on a hand-designed direction, memory and timing, a six-symbol input protocol, a predictable order of actors and objects, and a muted draft. No extra labels or learned parameters entered that pass. This has not been demonstrated for arbitrary text, persistent personal memories or the 52M writer. Numeric records are in `metrics/caucus_{summary,decisions,ranks,pairs,fits}_*.csv`.

## Additional attribution check • 27 December

Among correct actor choices on held Islands with the Previous return, exchanging only the assignment matrix changed 1931 of 1943, 1847 of 1944 and 1859 of 1940 to the opposing person. All those switches kept the correct action, object and stop. Of the repairs, 978 of 979, 923 of 971, and 897 of 968 switched to the opposite person. Changing only the query also moved choices. On matched histories 1921, 1777 and 1793 correct choices switched in both interventions. A programmed local association can exert causal control over the person with the action intact. This does not show that the parent has independently learned the association or that the correct person would stay available after more text.

The GRU also switched 1747/1944, 1417/1420 and 1702/1704 of its correct actors. Starting with a fully correct event and switching only its actor happened 1503, 0 and 191 times. Independently regenerating the suffix after changing a name is an important part of this comparison. The [18 rows](metrics/caucus_switches_001.csv) include all courses. This count was planned after the main scores. The first draft of the auxiliary suffix count used the wrong bit for stop and always read zero. Corrected to bit 4 with an independent check against the exact packed response. No changes to fitting, gates, original responses or intervention counts.

    python -I -B caucus_switches.py write
    python -I -B caucus_switches.py test
