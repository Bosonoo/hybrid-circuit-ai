# Proposal: the circuit on its own ground, irregular time (11 December 2026, 11:49 am)

Status: **proposal only, not approved to run.** The owner asked for it to be written up.

- When: after circuit E's conversation result is reported. Part A needs circuit E's trained network. The order
  among the waiting proposals is the owner's to set.
- Before any code: copy the marks and predictions below into a new `pass_marks_timing.txt`, time-stamped, as
  usual.

## Why

So far every test has run on a fixed clock: a character, or a silent slot, every 20 ms. That is a standard network's
home ground. The property the circuit has and a ticking GRU lacks is that its time is physical:

- **Each step follows the exact exponential for its length**, so the same trained circuit can run at any step
  rate. Already measured: 8 steps a beat against 4 changed held memory by under 0.6 bits, and circuit E practised
  with 2 and 4 steps a character mixed.
- **A silence can be covered in a few long steps** instead of 2-4 steps every 20 ms.
- **What happens to its state over any length of time is built into its equations.** A network told the elapsed
  time as a number has to learn what that number means, and only over the range it practised.

The claim worth testing: **the circuit keeps its scores at step rates and pause lengths it never practised, where a
time-aware GRU does not.**

A correction to what was said earlier in the side chat. On a digital chip, including the FPGA, the circuit is not
expected to be cheaper than a GRU that steps once per character: the circuit takes 2-4 steps per character. Its cost
advantage over a GRU that ticks every 20 ms comes only from skipping silences. Its larger cost advantage would come
only in analog parts, where stepping is the physics itself. The cost numbers here are therefore reported, not
marked.

## Arms

- **Circuit E:** the trained network from its conversation practice, unchanged.
- **H:** the GRU with the copy path, unchanged. It ticks every 20 ms, silences included, and cannot change its step.
- **H-Δt, the fair rival:**
  - H's network, plus one input line carrying log(elapsed time ÷ 20 ms) since its last step.
  - It steps once per character heard or said. A silence takes no step of its own: it becomes the elapsed time
    carried in with the next character.
  - It uses the same size and practice as H: 1,750 updates of 1-3-turn runs, then 350 of 12-turn runs, with
    silences of 1-50 characters as in `remember.py`.
  - This is the standard way to give a sequence network a sense of real time.

## Tests (part A: the turn-based conversations; all eval except training H-Δt)

Practice used characters every 20 ms, silences of 1-50 characters (up to 1 s) after the question, and, for the
circuit, 2 or 4 steps a character. Everything below beyond that was never practised.

- **Pause:** a silence after the question of 1, 5, 20 and 60 s. The 1 and 5 s values are as in `remember.py`'s
  tests; 20 and 60 s are new.
- **Rate (circuit only):** 1, 8 and 16 steps a character, against its usual 4.
- **Skip (circuit only):**
  - every silence is covered in steps that double from 20 ms (20, 40, 80 ms and so on), with the last step cut to
    fit;
  - at most 12 steps for a minute, against 12,000 at 4 steps a character.
- **Slow typing (reported, not marked):** gaps between the person's characters drawn from 20-200 ms. Neither network
  practised this.

**Measures:**

- naming the subject on single questions;
- follow-ups naming the earlier subject;
- never-seen subjects named;
- loops;
- real words.

**Cost (reported):**

- steps and multiply-adds per second of conversation, while talking and during silence;
- the circuit counted with and without skipping.

## Marks (every seed tested)

- **V (validity):** at practised timing, H-Δt names the subject within 5 points of H. Otherwise it is a weak rival
  and R4 is not judged.
- **R1 (rate):** the circuit at 8 and 16 steps a character names the subject within 3 points of its own score at 4.
- **R2 (skip):** with skipping, the circuit's naming at 1 and 5 s pauses is within 3 points of normal stepping.
- **R3 (long pauses):** the circuit's naming at 20 and 60 s is within 5 points of its score at 1 s.
- **R4 (the advantage):** at 60 s, the circuit's naming is at least 10 points above H-Δt's.
- **Reported, not marked:** H at every pause, the circuit at 1 step a character, slow typing, all the costs, and
  follow-ups, never-seen subjects and loops for every condition.

## Predictions (chance of passing)

| V | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| 70% | 75% | 50% | 40% | 30% |

Reasons:

- **R1:** the evidence above, and its mixed-step practice.
- **R2:** a long step holds each gate at its midpoint value, and gates change as voltages relax, so error grows
  with step length.
- **R3:** over a long silence the circuit's state relaxes towards rest. The notebook keeps the facts exactly, so
  naming may survive, but nothing in practice shows it.
- **R4:** H-Δt may handle unseen pause lengths better than expected, because its input is a logarithm.

**Costs we expect:**

- talking: H-Δt cheapest (1 step a character), then H (1 tick per 20 ms), then the circuit (2-4 steps per 20 ms);
- silence: the circuit with skipping and H-Δt both near zero, and H ticking 50 times a second.

## Part B (later, only if part A passes R3 and R4)

The same test on the stream, where the network also decides when to speak and stays quiet. That needs a circuit
trained on the stream, which is affordable only once the layered circuit (`proposal_layered_circuit.md`) trains
fast. Its marks would be written then.

## Seeds and cost

- **H-Δt:** three seeds, a few hours on the GPU in all.
- **Circuit E and H:** the existing networks, every seed that exists when this runs. The tests are eval only.
- A minute's pause at 4 steps a character is 12,000 steps per question, so the 60 s tests use batches of 256
  questions and take minutes a condition.
- One declared revision: if V fails, train H-Δt again with pauses of up to 5 s in practice, nothing else changed.

## Code plan

- A new `timing.py`, importing `remember.py` unchanged.
- The skip and rate conditions call the circuit's existing step with its step length (`dt`) set per step. No change
  to the circuit's equations.
- H-Δt is a subclass in `timing.py`.
- Selftest first:
  - the circuit at 4 steps a character with skipping turned off gives exactly `remember.py`'s own test numbers;
  - with every gate held fixed, one long step equals many short ones to 1e-9 (64-bit);
  - H-Δt at practised timing steps once per character, and its silences take no step;
  - the cost counter matches a hand count on a 3-character example.
