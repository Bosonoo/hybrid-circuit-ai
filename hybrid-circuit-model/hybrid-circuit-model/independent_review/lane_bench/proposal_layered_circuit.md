# Proposal: a layered circuit E that trains all its time steps at once (11 December 2026, 11:16 am)

Status: **proposal only, not approved to run.** The owner asked for it to be written up. It belongs to the
circuit-first line the owner chose on 11 December: the circuit plus its exact notebook, self-contained. Run it after
circuit E's conversation practice is reported, since that result is its comparison. Before any code, copy the marks
and predictions below into a new `pass_marks_layered.txt`, time-stamped, as usual.

Origin: a design another model (Gemini) proposed, a "Kirchhoff Conductance Transformer". Most of that design is a
Transformer with leaky memory channels, its feed-forward layers, normalisation and projections are ordinary signed
matrix arithmetic, and it is meant to start from a pretrained large model, which is the line set aside. One point
in it is sound and fits this project, and that is all this proposal takes.

## Why

Circuit E's training is slow for a structural reason, not a tuning one.

- Every node is gated by every node, its own included, so each 20 ms character's 2-4 steps depend on the step
  before.
- The card has to run thousands of tiny steps one after another, and it waits on launching them.
- Replaying recorded pieces (`remember.py --graph`) made this about 5 times faster, but a 12-turn update still takes
  14-26 s.
- That slowness is why circuit E got 262 conversation updates overnight where the GRU got 2,100.

Now suppose the nodes are arranged in layers, and **each layer's links take their gates only from the layers below
it** (no links within a layer, none from above). Then, given the layers below, every node's exact step becomes

  v[k+1] = a[k] · v[k] + b[k]
  a = exp(-(up + dn)·dt / C)
  b = (1 - a) · (up·V_S + I) / (up + dn)

where up and dn are its conductances, both set by the layers below, and I is its input current. Two things follow:

- **The whole sequence can be computed at once.** Steps of the form "a × old + b" combine in any grouping, so all of
  a layer's time steps can be computed together on the card (a parallel scan) instead of one at a time. The layers
  are then worked out bottom to top.
- **It stays numerically safe.** In this circuit a lies between 0 and 1 and b is never negative (conductances and
  input currents are never negative), so the scan has no cancellation.

The physics does not change:

- every link is still a non-negative conductance gated by a node's voltage;
- every node is still a capacitor;
- the exact exponential step, with gates re-read at the midpoint, is unchanged (the midpoint reads the layer below
  halfway through the step).

It is still buildable: it only restricts which links exist. It is also easier to pipeline on the FPGA.

The resulting cell is nearly the core of Mamba, a fast modern sequence model: a decay and an input that depend on
what arrives, stepped by the same exponential rule, but here with physical conductances.

**What it may cost.** The circuit loses feedback within a layer, so it may be worse at keeping track of things from
moment to moment. The evidence so far suggests it may not matter much: the GRU without a copy path failed to name
subjects too (0% on never-seen ones), and the notebook and copy path are what carried naming. Testing that is the
point of the experiment.

## The network (arm L)

- **Inputs:** E's input nodes and input currents, unchanged.
- **Hidden layers:** 4 layers of conductance nodes. Each node is gated by every node in every layer below it (input
  nodes included) and by no other node. Capacitances and rest values are set up as in E.
- **Size:** chosen to match E's 2,102,278 trainable numbers. For example, 4 layers of about 380 nodes come to about
  2.2 million links. Fix the exact sizes in the pass-marks file.
- **Notebook:**
  - E's rules exactly: one 8-bit note after every character heard (not in silence), at most the last 256 notes, the
    same matching with a null note, and recall pushed as current into 32 recall lanes.
  - Key, value and query nodes sit in layer 3. The recall lanes count as inputs to layer 4.
  - In training, every query reads only notes written before it, worked out for all time steps at once
    (attention with a causal mask and a window of the last 256 notes).
- **Copy path:**
  - E's rules: each note remembers the character heard after it; 32 copy-query nodes sit in layer 4; the blend is
    added to the output nodes.
  - A note takes part only once its next character has been heard.
- **Outputs:** output nodes gated by layer 4 (and below), p = softmax(β · v_out), as in E.
- **When talking:** the same circuit is stepped one character at a time, exactly like E, so every existing test
  (test, speak, converse, followup) runs on it unchanged.

## Checks before any training (selftest)

1. Computing a random layered circuit all at once gives the same voltages as stepping it one step at a time: within
   1e-9 in 64-bit, within 1e-5 in 32-bit.
2. The training loss computed all at once, notebook and copy path included, at 256 notes, equals stepping it
   character by character the way the tests do: within 1e-5. This is the same check as `piece_check.py`.
3. Its gradients equal those of the step-by-step version within 1e-4.
4. The wiring mask allows no link from the same layer or from above.
5. Timing and card memory for one 1-3-turn update and one 12-turn update of 128 rows, at 2 and 4 steps a character,
   measured before the run and written into the pass-marks file.

## Recipe, tests and marks

- **Recipe:** exactly circuit E's run of 11 December (`pass_marks_turns.txt`, written 7:49 am):
  - 1,750 updates of 1-3-turn runs from scratch;
  - then 350 updates of 12-turn runs from that network;
  - batch 128;
  - the circuit learning rate (0.02, then 0.005);
  - 2 and 4 steps a character mixed.
- **Seeds:** seed 1 first; seeds 2 and 3 only if seed 1 passes everything.
- **Marks:** the same as E's and H's: M1, M2, C1, T1, S1, S2 (S2 split into naming and loops), with the same tests.
- **Also reported:** time per update, total training time, and card memory against E's at the same stage.
- **Comparisons:** circuit E (the run now in progress) and the GRU with copy path (H, three seeds, passed
  everything).

## Predictions (chance)

- At least 10 times faster per 12-turn update than E's replayed update: 85%.
- After the 1-3-turn stage, names the subject (M2) within 5 points of E's score at the same stage: 55%.
- After the 12-turn stage:
  - passes T1: 50%;
  - passes S2 naming: 45%;
  - passes S2 loops: 40%;
  - passes everything: 25% (the same as predicted for E).
- If it trains much faster but scores lower, the next step is more practice, which the speed now allows, as a
  declared revision: twice the updates, nothing else changed.

## Cost

- The GPU.
- If the speed prediction holds, the whole recipe takes well under an hour a seed, against several hours for E.
- The 12-turn stage needs care with card memory. All time steps of every layer are kept for learning: about 1,300
  characters × 2-4 steps × 128 rows × 1,500 nodes, roughly 2-4 GB in 32-bit. Keep layers for learning in pieces, or
  run 64 rows at a time, if it does not fit with other jobs on the card.

## Code plan

- A new `layered.py`, importing `remember.py`'s data, tests, `attend`, `copy_read` and `q8`. The seven fingerprinted
  files stay untouched.
- It defines a network with the same `start` / `char` / `logits` / `seq_loss` methods as E's, so `remember.py`'s
  tests can drive it.
- `seq_loss` uses the all-at-once scan; `char` steps one character, for talking.
- Registering arm "L" in `remember.py`'s `build()` is a small edit. Make it only when no job is running from
  `remember.py`.
- The scan has two parts:
  - inside each chunk of 64 steps, the products are computed directly;
  - across chunks, one short pass in sequence.
  - A log-space form also works, because every term is positive. No Triton is installed, so `torch.compile` is not
    an option.

## What this proposal does not take from the design it came from

- **Signed matrix layers, normalisation and feed-forward blocks.** These are not conductance physics.
- **Starting from a pretrained large model.** That is the big-model line, set aside on 11 December. Teaching the
  circuit LFM3's answers already failed: it recited the 48 practised pairs and got 0 of 6 new questions right.
- **Oscillator channels.** Capacitors and conductances alone cannot make a damped oscillating pair; that needs an
  inductor or an active stand-in.
- **Surprise-gated notes and eviction by least use.** These are worth testing, but separately: one change at a time.
  `proposal_write_and_seal.md` already has the check that decides between duplicate notes and note age.
