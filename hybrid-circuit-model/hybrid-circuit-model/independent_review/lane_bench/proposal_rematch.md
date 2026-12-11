# Proposal: a fair rematch, circuit E with two gates per node and a speed switch (11 December 2026, 12:13 pm)

Status: **proposal only, not approved to run.** The owner asked for it to be written up.

- When: after circuit E's conversation result is reported, since that run is the baseline. The order among the
  waiting proposals is the owner's to set.
- Before any code: copy the marks and predictions below into a new `pass_marks_rematch.txt`, time-stamped, as
  usual.

## Why

The GRU with the copy path (H) has beaten or matched the circuit on every head-to-head so far. Before concluding
the cell itself is weaker, two known handicaps of the conversation circuit should be removed.

**1. One gate per node.**

- Circuit E (and arms A-D) is built on `CircuitLM`, which calls `GateCircuit.dense` with its default of one gate
  signal per node.
- The project's own exp6 (`exp/README.md`, guardrail 4) found that two gate signals per node are about 4 times as
  efficient on text: one opens as the node rises, one as it falls. 8.3 million links with two gates scored 1.261
  bits per character, beating the 33 million-link one-gate baseline. That was one seed.
- With one gate, a node can only tell the nodes it drives "how much": its single signal scales their up and down
  links together. With two gates it can tell them "up" or "down".
- **A correction to the side chat's earlier claim:** the toy bench's circuit (`lane_bench.py`'s `CircuitNet`, used
  by `memory_density.py` and `hold_points.py`) already has two gates, with exp6's starting values. So the
  memory-density tie with the GRU (9.6-11.7 bits against 8.5-12.0) was already with two gates. Only the
  conversation circuits used one. Expectations below are modest for that reason.

**2. Speed and target are tied.**

- A node aims at (up × V_S + I) ÷ (up + dn) and moves at a speed set by (up + dn) ÷ C. The same sums set both.
- A GRU has a separate update gate for speed.
- If everything that drives node i is multiplied by one factor σ_i (its up and down links, bias, leak and input
  current), its target stays where it is and only its speed changes.
- That factor is a series switch in front of the node: the per-node version of the hold points' switch. A shut
  switch holds the node's voltage exactly, which is the "seal" of the write-and-seal proposal.

## Arms

All arms have E's notebook and copy path, about E's 2.1 million trainable numbers, and E's recipe.

| Arm | Gates per node | Speed switch | Nodes |
|---|---|---|---|
| E (the run now reported) | 1 | no | 1,024 |
| E2 | 2 | no | about 724, so that 4 × nodes² matches E's links |
| ES | 1 | yes | 1,024 |
| E2S | 2 | yes | about 724 |
| H (three seeds, passed everything) | GRU | GRU | - |

**Two gates (E2, E2S):**

- The second bank of gate signals falls as its node rises, with the starting values of exp6 and `lane_bench.py`
  (rising: gain 6-12, threshold 0.45-0.78; falling: gain −6 to −12, threshold 0.22-0.55).
- Input nodes and recall lanes get strong starting drive on their **rising** gates only. Silent inputs sit near
  0 V, where falling gates are fully open (exp6's pitfall 2).

**The speed switch (ES, E2S):**

- It goes on inner nodes only: not on input nodes, recall lanes or output nodes.
- A quarter of the inner nodes are controllers. Each controller drives the switches of three other inner nodes,
  each with its own gain and threshold: σ_i = sigmoid(a_i · v_controller + b_i).
- Controllers are ordinary nodes with no switch of their own. They are counted in the node total, so the arm's size
  is unchanged.
- It starts mostly open (a = 8, b set so σ is about 0.95 at the controller's rest voltage), so the arm begins close
  to E.
- The switch is a gate like any other: held through a step and re-read at the midpoint, so the exact step is
  unchanged.

## Tests and marks

The tests are those of `pass_marks_turns.txt` (M1, M2, C1, T1, S1, S2 with naming and loops), unchanged, and run
exactly as for E and H.

- **V (validity):**
  - the selftests below pass;
  - the arm does not collapse: its training loss at update 1,750 is no more than 10% above E's.
- **G1 (better than E):** the arm passes every mark E passes, and scores at least 5 points above E on naming the
  subject (M2) and on follow-ups.
- **G2 (the rematch):** the arm is within 3 points of H's three-seed mean, or above it, on M2, follow-ups and
  in-session naming.
- **Reported, not marked:**
  - time per update;
  - each arm's scores at the wall-clock time E's run took. H gets far more updates in that time, and that is the
    practical comparison.
  - switch openness during talking and during silence. The hold points' switches never shut, staying 0.43-0.83
    open.

## Predictions (chance of passing on seed 1)

| Arm | G1 | G2 |
|---|---|---|
| E2 | 40% | 15% |
| ES | 30% | 10% |
| E2S | 40% | 15% |

- At least one arm passes G1: 55%.
- Why the numbers are low: the two-gate toy circuit already only tied the GRU on memory density, and the switches
  may stay half open, as the hold points' did.

**One declared revision:** if the switches stay between 0.9 and 1.0 open all through training (unused), restart ES
and E2S with switches starting half open. Nothing else changes.

## Seeds and cost

- Seed 1 for E2, ES and E2S. Seeds 2 and 3 only for the arm with the best G1 result, and only if it passes G1.
- Each run is circuit E's recipe: 1,750 updates of 1-3-turn runs, then 350 updates of 12-turn runs at about
  14-26 s each with replay. Stage 1's time is measured in the selftest. Expect roughly half a day a run.
- Three runs at once fit within the card's limit of five jobs.
- This changes the node; `proposal_layered_circuit.md` changes the wiring. One change at a time. Whichever helps
  can be combined later.

## Code plan

- A new `rematch.py`, importing `remember.py`, `lane_bench.py` and `model/gpu_circuit.py` unchanged.
  - Two gates: `GateCircuit.dense(n, gates_per_node=2)`, with `CircuitLM`'s input and lane setup repeated inside
    `rematch.py`. The fingerprinted `lang/circuit_lm.py` stays untouched.
  - The speed switch: a subclass whose conductance step multiplies each switched node's conductances and input
    current by σ_i.
  - Arms "E2", "ES" and "E2S" are registered in `remember.py`'s `build()` only when no `remember.py` job is
    running.
- Selftest first:
  - with every switch fixed at exactly 1, ES's step equals E's step to 1e-12 (64-bit);
  - with the falling bank's links masked off, E2's step equals a one-gate circuit's step with the same weights;
  - a node with its switch at 0 keeps its voltage exactly over 60 s;
  - with a fixed σ, the node's target voltage is unchanged and its time constant is divided by σ;
  - the trainable count of each arm is within 2% of E's;
  - timing and card memory for one update of each stage.
