# LOOMROOM • try the circuit on the simulated keyboard

[Start the simulator in PowerShell](try_loomroom.ps1) from this folder on the research PC. The full [LOOMDESK](LOOMDESK.md) packages, Python environments, tokenizer library and matching study receipts are local. A clone has code and scores only. No downloads. The launcher ordinarily chooses Focus start 1. Start 3 is the one that passed the first six-turn example. This is a selected example from 30 attempts.

    .\try_loomroom.ps1 -Seed 3

1. Use a fictional example. Choose **1 Facts** and press **Show**. The example button fills the editable input. It never sends the example on your behalf. A purple display is the simulated owner page. On this opening the circuit should stay silent.
2. Try the **Who** and **Where** questions. **Show** presents each new line. When the circuit starts typing, the blue square is its pointer and red means a held press. The simulated key layout changes. The right side shows only the owner's submission and what really made it out, with drafts labelled separately.
3. Ask for the **Story**, then try **Recall** and **Withdraw**. Change the wording and see whether it still works. The circuit can ignore instructions to wait, use the wrong character, repeat part of a story or make up a different answer. Only text typed by this research circuit appears as its answer. A human reader should judge quality separately.
4. Press **Stop visit** or Escape during a turn to abandon the simulated world. **New visit** clears the visible discussion, the circuit's memory and the scene. A voluntary reset loses the earlier details. This is a simulator control. It earns no credit for understanding a cancellation.
5. For a direct text comparison on the same trained author without the motor or visual test, use the [console](MIXING_STUDIO.md).

### Scope

Short plain English, one line at a time, up to 256 printable ASCII characters and 52 words. Word segmentation in the model can be stricter. This is a narrow research build. No real screens, physical controls, automatic execution of requests or messaging service. Conversation data stays in process memory. The launcher and module do not record personal messages or reopen earlier conversations. The example menu uses the published test generator. No expected answer or example index goes to the writer. All messages, including edited examples, become pixels. Each new line advances the same actor on its own applied echoes. It has a 128-piece response limit. The simulator advances only during a turn and the 20-tick gaps. There is no background activity while waiting for a user. Frames in the viewer are sampled for display while the actor sees every simulated tick. Rhythm on the monitor depends on PC load.

### Tests

    .\try_loomroom.ps1 -Seed 3 -Layout
    .\try_loomroom.ps1 -Seed 3 -Check
    .\try_loomroom.ps1 -Seed 1 -Check

The hidden widget test exercises prompt selection, presenting a message, a stop, frame decoding and a reset. It never opens a visible window. The separate actor check reuses all six messages of the first archived visit. It requires the original action and writer-state hashes, actual output, cursor, timings in ticks, proposal counts, echo and stopping results back. Only the examiner's optional disk snapshot is omitted. Invalid input, abandoning a visit and restarting from a clean state are checked. Exact reproduction of an erroneous answer still means an error. Previous integration scores stand.

The first run of start 3 matched all six turns, displayed 245 sampled frames including the first turn after reset, and passed the stop and clean restart tests. The first hidden layout reported a requested window of 1157 × 654 pixels. No owner screen was viewed or acted on. Live use beyond the simulation is disabled.

Starts 1 and 2 reproduced the same six-turn controls for their respective archived outputs, with 230 and 242 sampled frames including the clean first turn after the stop. The sampling count depends on runtime. This checks the presentation adapter. It adds no new independent trials to the visit count.

### Revised course

The three Mixed profiles also passed the six-turn hidden replay, stop and reset checks, with 201 / 209 / 186 displayed samples in the timing-dependent widget tests including a fresh beginning. Use `./try_loomroom.ps1 -Arm mixed -Seed 2` for the profile with two complete visits on the small desk. It also made 14 mistakes in 62 normal turns. [The full results](LOOMDESK.md) include every other start, cancellation and failure. `python -I -B mixing_reading.py INPUTS order lesson` rebuilds the local anonymous comparisons, 864 pairs each for the two lesson orders and the original versus extended course. These are repeated task cases including failures.
