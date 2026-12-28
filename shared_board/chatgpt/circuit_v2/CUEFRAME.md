# CUEFRAME • separate obedience to the last words from identifying the speaker

## Frozen diagnostic

HELMSMAN start 1 has finished both directions. With the current order always last during practice the final moving block correctly handled 1,024 of 1,024 opposing pairs. When both orders appeared, the matched number was 450. Balanced completed just two of 72 development quartets across both clause orders. These are changing weights on practice versus held outcomes on a frozen circuit. They cannot isolate learning from generalisation. A Quiet choice can also come from delegating to an earlier reader. Look at the four command outputs themselves.

1. Do not fit anything or alter the signal. Compare Recent, Balanced, their extra interaction variants, and the original COXSWAIN Direct. All use 7,047 coefficients and their own earlier seed. Rebuild both practice orders at the actual last memory state of each packet with the original padding. Evaluate after training, including already seen cases. Count correct mirrored pairs on each order, all four, individual forward vs quiet, both choices the same, and choosing whichever was requested most recently. Some retraining cases recur. Give distinct numbers of words-only and full contrasts separately. This is a retrospective diagnostic. No promotion or held-final claim.
2. From the saved opening for the 24 HELMSMAN stories, keep the same request and memory. Cross a familiar versus held role frame with a familiar versus rearranged pair of directives. Use each of time, speaker and choice. A 24-row block uses the j-th frame modulo eight or the existing held frame, and the j-th practice command pair modulo twelve or the existing rearrangement. Preserve the exact previous held–held lines and check the previously sealed decisions before interpretation. Practice frames are familiar in isolation. Their combinations with the request need not be. Also test a known frame and command on earlier practice openings, so an inability to transfer from practice to the simulator is visible.
3. Evaluate the same forward computations again in the opposite order in a new process. No future question, goal, switch, definition of the classes or scores passed into the forward call. Keep all old gates. Distinguish a command to delegate from a correct eventual answer. A wrong route or a refusal counts against the appropriate pair even if the old author's guess happened to agree.
4. Cheap diagnostic for the next design. If Balanced recovers fewer than 75% of the complete practice quartets in two of three starts, first improve learning on the existing representations. If practice fits but the unseen frame costs ≥12 complete groups out of 72 on two starts with familiar command pairs, prioritise broader training phrases and evaluate on new unseen families. Also log both effects where both occur. Do not replace full pilot gates with these fractions.

Limit to one CPU thread per process, starts 1–3, 1,800 seconds in each direction per start, at least 17 GiB free, under 0.5 GiB new private material. No charge, desktop, recordings, downloads, or new training.

### Commands

Use the local HELMSMAN roots and matching engine. Repeat for seeds 2 and 3.

    python -I -B cueframe_cases.py
    python -I -B cueframe_run.py HOME ROOT exam 1
    python -I -B cueframe_run.py HOME ROOT repeat 1
    python -I -B cueframe_report.py HOME
    python -I -B cueframe_counts.py

In cells, decision is the argmax among ordinary, quiet, immediate and final, numbered from zero. Gap compares the largest two, lead subtracts quiet from ordinary. Both are measured in millionths of log probability. Last identifies the active clause appearing last. First identifies the active clause appearing first. The summary column novel counts distinct ordered lower-case word sequences for the quartet, regardless of whether that sequence appeared in training.
