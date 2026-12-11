# Proposal: Circuit Pointer v1, the circuit on the vision bench (11 December 2026, 12:37 pm)

Status: **proposal only, not approved to run.** The owner asked for it to be written up.

- This is the "circuit follows" step that `pass_marks_vision.txt` already plans "once three seeds agree".
- When: after the GRU's event runs of seeds 2 and 3 are reported.
- Before any code: copy the marks and predictions below into a new `pass_marks_circuit_pointer.txt`, time-stamped,
  as usual.

## Why

- **It is the owner's first aim.** The order stated on 5 December: natural mouse control comes first.
- **The best result so far is a GRU's.** On the vision bench, with the network driving its own cursor in practice,
  the event-seeing GRU (seed 1):
  - reached 99.5% of targets within 2 s;
  - kept its cursor estimate 0.50 pixels off after the cursor stopped;
  - stayed quiet in 98.6% of stretches with no target.
  
  Full frames failed every mark.
- **The circuit's own pointer tests have not passed:**
  - new positions: 74-82% against a mark of 90%, where a same-size standard network reached 94%;
  - named targets: 28-47% against 85%, where the standard network reached 79%.
  
  Neither test used events or closed-loop practice.
- **The decisive test** is the circuit with the recipe that worked: events in, closed-loop practice, on the same
  bench, marks and tests as the GRU.
- **The research list's rule for paid compute** (entry 24) is met only by a pointer that passes at toy size. If
  this passes, the owner's budget can go to drawing practice.

## The network (arm C)

- **Body:** the toy bench's circuit (`lane_bench.py`'s `CircuitNet`), which has:
  - two gates per node (rising and falling), with exp6's starting values;
  - a fixed resting start;
  - capacitances in log space, 0.002 to 2.0.
- **Inputs:** the 2,048 event lanes of `vision.py` (brighter and darker for each of the 32 × 32 pixels).
  - They connect through **rising gates only** (research entry 18).
  - An event lane is almost always silent, and a silent lane sits near 0 V, where a falling gate is fully open, so
    its falling gate would mostly signal "no event" and add a near-constant conductance (exp6's pitfall 2).
- **Outputs:** 10 output points, read in pairs as differences, so each value is signed:
  - move against stay (the move logit);
  - right against left, and up against down (velocity, up to 2.5 pixels a tick, as the GRU's tanh head);
  - the same two pairs again for where it thinks the cursor is.
  
  On the board, each pair's difference would become one line's voltage away from rest: the Pico bridge's mapping.
- **Size:**
  - Inner points are chosen so the trainable count matches the GRU event arm's (about 2.81 million, from its result
    file). With rising-only inputs that is about 460 inner points.
  - The exact number goes into the pass-marks file.
- **Timing:** 20 ms ticks as in `vision.py`, at 2 or 4 exact steps a tick, mixed in practice as for circuit E. Tests
  use 4.

## Practice (the GRU's recipe, unchanged where it can be)

- **Updates:** 3,000 updates of 32 streams × 512 ticks.
- **State:** carries on across windows; a stream powers on from blank with a chance of 5% a window.
- **Closed loop:** the network drives its own cursor with a chance rising from 0 to 0.8 over the first 1,000
  updates. The teacher's answers are given for whatever state is reached.
- **Loss:** move + 4 × velocity + 4 × position, with gradients clipped at 1.0, as the GRU.
- **Learning rates:** the circuit's own, from the project's rules: 0.02 for links, 0.01 for the per-node settings
  (a, b, c), with the GRU's cosine schedule.

## Tests and marks

The bench's own tests and marks, unchanged: closed loop, from blank, 200 test streams of 30 s.

- **CP1 (the circuit can point), on every one of three seeds:**
  - reaching (V2): on the target within 2 s for at least 90% of targets;
  - cursor estimate after it stops (V1 after stop): 1.0 pixel or less;
  - quiet (V3): never says "move" in at least 90% of stretches with no target.
  
  These are the marks the event GRU passed.
- **CP2 (against the GRU):** reaching (V2) within 5 points of the event GRU's three-seed mean.
- **Reported, not marked:**
  - V1 while moving (the GRU missed it by 0.02 pixels);
  - V2s, targets already there at power-on: changes alone cannot see these, and the GRU scored 0%;
  - median time to a hit and how straight the paths are;
  - time per update;
  - each network's scores at equal training time.

## Predictions (chance of passing)

- CP1 on all three seeds: 35%.
- CP2: 25%.
- Why not higher:
  - The circuit has learned more slowly than a GRU in every comparison so far.
  - The GRU itself needed closed-loop practice to go from 42% to 99.5%.
  - 3,000 updates may be short for the circuit.

**One declared revision:** if V2 lands between 50% and 90% and the training loss is still falling at update 3,000,
run 6,000 updates instead. Nothing else changes.

## What follows

- **If CP1 passes:**
  1. Run the Pico mouse bridge (`pico/code.py`, never run yet) with a hand-set voltage first.
  2. Run the live demo: a patch of the PC's screen → events → circuit → two line voltages from the board → Pico
     → the real mouse, with the arm switch closed only while watching.
  3. Use rented GPUs for drawing practice (`proposal_crossing.md`), per entry 24.
- **If it fails:**
  - The demo runs with the GRU while circuit work goes on.
  - The result is evidence about circuit against GRU on the owner's main aim.

## Seeds and cost

- Seed 1 first; seeds 2 and 3 at once if seed 1 passes CP1.
- The PC's own card, at no cost.
- The circuit takes 2,048 steps per window against the GRU's 512 ticks. Time per update is measured in the
  selftest. Expect about a day a seed.
- It counts toward the card's limit of five jobs, alongside the main session's jobs. Each run uses about 2-3 GB of
  card memory.

## Code plan

- A new `vision_circuit.py`, importing `vision.py` and `lane_bench.py` unchanged.
- Its network has the same `forward(x, h)` → (move, velocity, position, state) as `VisionNet`, so `vision.py`'s
  practice, closed-loop bench and tests drive it unchanged.
- The event lanes may be fed straight in as gate signals, since nothing gates them.
- Selftest first:
  - `vision.py check` still passes;
  - stepping 512 ticks in one call equals 512 one-tick calls (as `stream.py`'s probe);
  - with the falling-bank links of the inputs masked, the network's step equals `CircuitNet`'s step with the same
    weights;
  - a still screen sends no events, and with no events and the cursor still, the move output stays at its resting
    value;
  - the trainable count is within 2% of the event GRU's;
  - time and card memory for one update at 2 and at 4 steps a tick.
- Networks are kept beside the repository, in `~/Documents/data/vision`, never in it.
