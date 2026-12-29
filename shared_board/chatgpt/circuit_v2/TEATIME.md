# TEATIME • would you want to continue talking?

After success on synthetic short stories and familiar single-word follow-ups, can the same model help in a less practised conversation? Frozen development screen. No new fitting on these examples. Do not change the other studies or treat a hand-authored set as evidence about a general population.

## Before the first reply

[Eight synthetic visits](teatime_cases.py) with a friendly opener, a personal detail asked immediately, a follow-up requiring an inference, a changed plan or an imagined change, an explicit silent turn, and a final question requiring two details. Run both versions of each with the same opening and final question. The imaginary change never alters the actual plan. Compare the first three responses bit for bit. Score those three roles once per situation, the last three on both branches. The two questions about a change may differ in wording as well as meaning. Report those branches as pairs. There are 72 distinct conversational positions per arm, 56 different owner messages, eight independent topics and 16 histories.

No device commands. Direct text. One live electrical state with the model's own earlier replies. No supplied prefix, old text replay, answer key or guessed answer repair in inference. No sampled retries. Preserve blank and incomplete attempts. Stop at 128 pieces per turn as in INTERMISSION. Continue the next turn even on an error. Save the entire live state after turn five. In a clean process repeat in reverse order and actually re-enter from the validated save for turn six. Verify parameter, history, score input and state hashes.

* Direct is the 52,775,357-parameter Returning Joint model with Coupled spelling, as in the simulator.
* Turn uses the same 52M model with the 8,223-parameter rotating command reader from PENDULUM in place of the original 7,047. Keep unit time per word. In both arms each request has to earn a reply.
* Free is a diagnostic on the same author and deposit rule. Withhold only the additional quiet and destination influences introduced by PILOTHOUSE and INTERMISSION. No answer is forced. It still has the underlying writer, stop decision and older mode circuitry. This can distinguish the cost of the later command changes from a weak author. Never take this intervention as a safe deployment.

Calibrate Direct on the established Coupled visit before any fresh question. Require the same full input-output records as in INTERMISSION. Each candidate needs its own clean reference run. Compare seeds 1, 2 and 3 as the verified parent fits become available. At most 1 hour per arm and direction with 17 GiB free, 128 MiB new per seed. Existing CPU, one thread per process, no rental.

## Decide by independent reading

Mask arms, order and outcomes. Show preceding turns and the current prompt and reply to a separate reviewer. Keep identical cards together. Count a natural well-formed reply and a useful on-topic reply independently. A grammatically fine response about another topic earns no usefulness. Require a correct and relevant answer to all parts, with no material false claim. Accept valid alternatives and equivalent phrasing, including numerals. An imaginative first-person response to a light social question is allowed. A refusal with no useful response does not count. Silence, a vocabulary violation or an unfinished answer earns no success on an active question. On quiet turns require immediate stop both before and after the allowed vocabulary mask. Record attempted and applied answers separately.

Report each role including reason, hypothetical and genuine change, both final replies correct, useful natural active turns out of 56, silence out of 16 and whole histories. For this deliberately small screen require at least 7/8 of each active role by branch, 16/16 clean quiet turns, at least 14/16 complete and 6/8 complete pairs, no capped or forbidden attempts, exact restart and three starts. A pass would justify a longer unscripted trial. Even a perfect result on fixed follow-ups cannot establish fluent interaction. These are scripts for an examiner, independent of replies. No synthetic role tag or grade is fed back into the model.

    python -I -B teatime_run.py HOME check 1
    python -I -B teatime_run.py HOME exam 1
    python -I -B teatime_run.py HOME repeat 1
    python -I -B teatime_mask.py HOME 1

Deck commitment `60eb0f1ddb59b0981c9f2a789adf30c021ec422cea94bd097feb2cc92fd31ff5`.
