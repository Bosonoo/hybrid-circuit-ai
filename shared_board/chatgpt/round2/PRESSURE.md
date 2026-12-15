# J2R. Will the same companion keep its hand still when asked?

[Pass marks](pass_marks_J2R.txt) · [Initial results](../LOG.md)
· [Grammar](pressure_course.py) · [Practice](pressure_fit.py)
· [Second set](pressure_second.py) · [Scoring](pressure_report.py).

The J2 pressure voltages are part of the original hand. Nothing in
the execution program changed. This revision restarts from the same
six Z1R networks. Use all six final J2R runs to make the B1 packages.
A familiar command, pauses, unexpected motion, a new request and
different rendered controls have different tests. A perfect response
to a request to press means little if the model also presses when
asked to leave the control alone.

## Changes in practice

* Alternate batches of 96 original or revised requests, starting with
  the original set at update zero. Both kinds include the same
  36 visible click, 24 point, 24 quiet and 12 blank-screen cases.
  Pressure still has only the real 72-tick demonstrations as targets.
  Keep positions known to the teacher at each tick, motion, velocity,
  pressure, endpoint emphasis, and pauses of at most 12 ticks.
  The extra groups have 1,190 positive, 3,000 pointing and 840
  quiet templates, before colours. The eight original conversation
  examples in each batch are still present. The teacher supplies
  human-written templates, negations, cases and intended behaviour.
* For each batch add 24 rehearsal messages. Four each from earlier
  alias, animal, board game, shape, picture and sight requests.
  Reuse the first 24 scenes and poses. Pass these through the
  **same** weights with the previous pathway frozen. A special loss
  for this subset discourages changes to the old drive and old planned
  pressure during the first 72 ticks. This is a designed preservation
  objective and a supplied distinction at training time. No task or
  click flag goes into any model. No second network or outside rule at
  inference. The pressure and location are measured from actual free
  trajectories on the tests.
* Each update uses 1.45 times endpoint loss, 0.75 times motion loss,
  10 times speed loss, three times contact loss, 0.08 times mean
  opening and 0.8 times the earlier drive penalty. Increase penalties
  on movement and contact in the dark by a factor of five. The extra
  drive penalty is squared change in the injection plus 0.2 times
  smooth L1 on pressure. Use J2 AdamW, rate 0.0019, 180 warmup,
  and its decay extended to 9,600 steps. Enable deterministic torch
  algorithms in this fit. No choice of timing, threshold or model.
  The paired checksum includes the extra requests.

## Fresh controls

Use seed salt 782311 on every panel. Check overlap after removing
case, punctuation and filling the same colour across both lesson
sets, the old reserves, H1 actions, the new W and N. Also check the
positions in each case. Draw new positions for the contact controls.
N has 12 matched utterance patterns. Insert only do not or don't.
Count every actual click, prohibited press, move and complete still
period on all 192 pairs. No response is fed back. The N control is a
generated prohibition at one difficulty, separate from emergency
interruption or general refusal. No operation outside the local tests.

Run the following from here with private CIRCUIT_WORK, BENCH_ROOT
and the same local CPU/GPU setup as J2. Complete the first J2 contact exam
and new baseline records before fitting the second time. In the
commands below each list of names can be split across workers. The
older exam scripts are unchanged. The first two JN comparisons go in
checks, the new one and its audit in results/J2R.

```sh
python -I -B pressure_second.py check
python -I -B pressure_report.py --check
python -I -B pressure_fit.py check --device cpu
python -I -B pressure_fit.py check --device cuda
python -I -B pressure_second.py Z1R C1 G1 C2 G2 C3 G3
python -I -B pressure_second.py J2 C1 G1 C2 G2 C3 G3
python -I -B pressure_report.py --before --export
python -I -B pressure_fit.py C1 G1 C2 G2 C3 G3
python -I -B lineage.py --source Z1R --tag J2R --steps 9600 --family mouse --frozen pressure
python -I -B pressure_second.py J2R C1 G1 C2 G2 C3 G3
python -I -B contact_test.py C1 G1 C2 G2 C3 G3 --prefix J2R --stage contact
python -I -B contact_test.py C1 G1 C2 G2 C3 G3 --prefix J2R --stage cpu --device cpu
```

Repeat the contact_test invocation for all, social, vision, layout,
route and both with the same J2R prefix and default GPU device.
Complete the earlier J2 export first, then run the following.

```sh
python -I -B pressure_report.py --export
python -I -B lineage.py --source Z1R --tag J2R --steps 9600 --family mouse --frozen pressure --published
python -I -B audit.py J2R
python -I -B history.py --export
```
