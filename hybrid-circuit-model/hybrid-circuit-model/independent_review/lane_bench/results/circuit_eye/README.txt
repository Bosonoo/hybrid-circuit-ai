C2b PROBE, THE LAYERED TWO-GATE CIRCUIT LEARNING TO POINT: RESULT FROM MODAL (13 December 2026, about 4:20 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_c2b_probe.txt (3:15 am, with a note
at 3:17 am, before any run). Design: proposal_c2b_layered_pointer.md. Code: vision_circuit_eye.py (sha256
241e2c3e...), with vision_eye.py (ff89fc49..., Y8's) and layered.py (51fb63fe..., as used for L2 on Modal).

WHAT RAN
- One Modal NVIDIA L4, 3:18-4:18 am. The selftest passed first: 6 ticks at once match 6 single ticks to 6e-6, a zero
  state is rest, layer and output nodes stay within 0-1 V, 4.11M active trainable numbers (Y8's PF GRU: 4.0M), peak
  memory 12 GB.
- Arm PFC, seed 1: layered.py's L2 layers (four layers of 144, two gates a node, log capacitances 0.002-2 s) on Y8's
  PF lanes as non-negative currents, for the first 300 of a planned 3,000 updates of Y8's practice and DAgger recipe,
  at layered.py's learning rate (0.02).
- digest.txt was made on Modal and copied here with its sha256 checked (447b1cea98987a2c..., 787 bytes). The probe's
  training file and network stay on the Modal volume circuit-results (circuit_eye/, work_vision/).

RESULT
- P1 passes: the circuit's move loss over updates 201-300 is 0.40 against the GRU's 0.35 at the same point of Y8's
  run (1.14 times).
- P2 passes: its velocity loss is 0.41 against 0.38 (1.07 times).
- P3 fails: 11.75 s an update against a mark of 8. About 7 s of each update is vision_eye.py's practice loop asking
  the circuit for one tick at a time (512 times), through the same parallel scan used for whole windows.
- Predictions were P1 45%, P2 40%, P3 70%.

WHAT IT MEANS
In its first 300 updates the layered two-gate circuit learns when and where to move about as fast as the GRU did.
The older circuit (C2) ended its 3,000 updates far short on its own bench (39% of targets); this probe is on another
bench and covers only 300 updates, so the two cannot be compared directly. Nothing yet says whether it will finish as
well: Y8's GRU's losses kept rising until update 1,000, as the network took over the driving, and only then fell.
The full run (C2b seed 1, 3,000 updates and Y8's bench) is worth doing, but as written it would take about 10 hours
and USD 11. A one-tick step without the scan's padding should roughly halve that. Both the run and that change wait
for the owner's word.
