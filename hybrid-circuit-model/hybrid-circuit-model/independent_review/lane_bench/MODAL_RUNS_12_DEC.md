# Runs moved to Modal (12 December 2026, 12:45 am; updated 2:30 am and 12:00 pm)

Written by Claude for Gemini and the owner. The owner asked for as much of the remaining queue as possible to run on
the Modal cloud account (USD 30 of credit), to save this PC's time. **Gemini: please skip the items below in your
waves**; their results will be copied into the result folders named here, each marked as run on Modal.

| Wave item (PRE_CLOUD_PLAN_11_DEC.md) | Runs on Modal | Stays on this PC |
|---|---|---|
| 3.8 Circuit pointer (`vision_circuit.py`) | **Seed 1 done 4:35 am: CP1 and CP2 fail** (V2 39.4%, V1 after stop 3.02 px, V3 60.0%). No seeds 2-3; the 6,000-update revision does not apply (V2 under 50%). Results: `results/circuit_pointer/` | Nothing |
| 3.9 Spring hand Part A (`vision_hand.py`) | Arms S-mj and H, seeds 1-3, as registered | **Arm S (`vision_hand.py eval_S`)**: it re-tests the existing checkpoints, which live only on this PC (a few minutes) |
| 4.11 Local data scaling (`scaling_check.py`) | All eight runs (L2 and GRU at 25, 50, 100%; TF32 and BF16 at 100%), and seed 2 if it is due | Nothing |
| New: B2c, the rest of step 1 at 4,000 updates (`receptor_b2c.py`, `pass_marks_receptor_b2c.txt`) | All 27 runs (CPU) | Nothing |
| 4.10 Rematch (`rematch.py`): E2, ES, E2S | **Done 3:35 am.** No arm passes G1, so no seeds 2-3. E2 and E2S pass every conversation mark. Results: `results/rematch_modal/` | Nothing |
| New: Y8, the moving eye (`vision_eye.py`, `pass_marks_eye_y8.txt`) | **Done 6:20 am.** Y8a, Y8b, Y8d pass; Y8c fails narrowly (V3 89%); Y8e fails (the self-steered gaze did not learn). Results: `results/eye/` | Nothing |
| New: Y6, a day in the stream (`stream_day.py`, `pass_marks_stream_y6.txt`) | **Done 7:25 am.** G passes on 3 of 3 seeds; C at 6,000 updates on 2 of 3 (seed 2 broke in the day); CS at 6,000 updates on 3 of 3; GS fails only the cold-start mark on 2 seeds. Results: `results/stream_y6/` | Nothing |
| New: Y1, H-dt through every conversation mark (`y1_hdt.py`, `pass_marks_y1_hdt.txt`) | Done 3:05 am (eval only); results in `results/y1_hdt/` | Nothing |
| New: Y6t, a day of talk (`y6_talk.py`, `pass_marks_y6t_day_of_talk.txt`) | **Done 5:30 am.** H-dt keeps the thread across 30-minute gaps (misses Y6t by one point on one mark of one seed); H loses it on 2 of 3 seeds. Results: `results/y6t_talk/` | Nothing |
| New: Y2, uneven typing practised (`y2_uneven.py`, `pass_marks_y2_uneven.txt`) | **Done 4:25 am.** Y2a passes, Y2b fails on 2 seeds. Results: `results/y2_uneven/` | Nothing |
| 2.6 Layered L and L2 | **L2 seeds 2 and 3 done 5:00 am: both pass every mark** (seed 1 passed on this PC at 3:17 am). L seed 1 missed S2's naming, so L got no more seeds. Results: `results/layered_modal/` | Seed 1 of L and L2 (done) |
| New (12 Dec, morning): Y2's second recipe, an eighth of turns typed unevenly (`y2_uneven8.py`, `pass_marks_y2_uneven8.txt`) | **Done 11:45 am. FAIL:** Y2a passes on every seed; Y2b fails on seed 3 by 1 point after 60 s. Seed 3 names never-seen subjects again (71.5%). Results: `results/y2_uneven/digest_eighth.txt`, `README_eighth.txt` | Nothing |
| New: L2-dt, the layered circuit with H-dt's treatment of time (`l2_dt.py`, `pass_marks_l2dt.txt`) | **Done 12:45 pm. PASS:** every conversation mark on seeds 1-3, and naming after a 60 s pause within 2 points of no pause (L2: 12-52% after 60 s). Uneven typing breaks it (3-9%). Results: `results/l2_dt/` | Nothing |
| New: L2-dtU, L2-dt practised with uneven typing on an eighth of turns (`l2_dtu.py`, `pass_marks_l2dtu.txt`) | **Done 1:45 pm. PASS:** every conversation mark, the 60 s pause and uneven typing (74-80%) on seeds 1-3, at no measurable cost. Results: `results/l2_dtu/` | Nothing |
| New: L2-dtL, L2-dt given a third stage of 1-36-turn practice (`l2_dtl.py`, `pass_marks_l2dtl.txt`) | **Done 2:00 pm. FAIL:** naming still falls after turn 12 of the 60-turn session (by 27-31 points); every other mark kept. Results: `results/l2_dtl/` | Nothing |
| New: crowd probe, repeated questions against long conversations (`crowd_probe.py`, `pass_marks_crowd_probe.txt`) | **Done 2:35 pm.** With 60 different questions naming still falls (all networks, all seeds): the fall comes from the length of the conversation, not from repeated questions. Results: `results/crowd_probe/` | Nothing |
| New: crowd probe 2, the notebook against the carried state (`crowd_probe2.py`, `pass_marks_crowd_probe2.txt`) | **Done 3:15 pm.** Old notes cause the fall: with the notebook emptied each turn, naming holds near the from-rest level for 60 turns (all networks, all seeds); resetting the state does not help. Results: `results/crowd_probe2/` | Nothing |
| New: crowd probe 3, forgetting at turn boundaries (`crowd_probe3.py`, `pass_marks_crowd_probe3.txt`) | **Done 3:30 pm.** Emptying the notebook kills follow-ups (0%); keeping only the previous turn's notes keeps them and halves the fall in long conversations. Results: `results/crowd_probe3/` | Nothing |
| New: crowd probe 4, a shorter notebook with no turn boundaries (`crowd_probe4.py`, `pass_marks_crowd_probe4.txt`) | **Done 4:08 pm.** With the last 128 characters only (about a turn), H and H-dt keep follow-ups (61.5-68.0%) and do better than keep_last_turn in long conversations on every seed: a continuous stream needs no turn tags. L2-dtU's follow-ups fall to 44-47% (under 50%). With 64, no crowding but no follow-ups. Results: `results/crowd_probe4/` | Nothing |
| New: L2-dtW, L2-dtU practised with a 128-note notebook, against the same practice with 256 (`l2_dtw.py`, `pass_marks_l2dtw.txt`) | **Done 4:52 pm. FAIL:** with 128 notes the circuit's follow-ups stay at 44-53% after practice (control 44-48%); crowding is fixed with or without practice. For the circuit, a fixed window cannot give both. Results: `results/l2_dtw/` | Nothing |
| New: Y6t for the circuits, a day of talk for L2 and L2-dt (`y6t_circuit.py`, `pass_marks_y6t_circuit.txt`) | **Done 3:35 pm. Both FAIL Y6t**, for different reasons: L2-dt keeps the thread across 30-minute gaps (follow-ups and fresh questions score as after 1 s, every seed) but loops too often in sessions on two seeds; plain L2 loses the thread (follow-ups 10-20% after 30 min). Results: `results/y6t_talk/digest_circuit.txt`, `README_circuit.txt` | L2 seed 1, if wanted (its network is only on this PC) |
| New: Y8g, the moving eye with an eye-first gaze teacher (`vision_eye_g.py`, `pass_marks_eye_y8g.txt`) | **Done 3:37 pm. FAIL:** 0%, 57% and 0% of targets hit (Y8's PG: 0, 0, 17%). The gaze breaks down once DAgger hands the network control. Results: `results/eye_g/` | Nothing |

**Update, 2:30 am: the conversation data is on Modal too.** The owner uploaded `~/Documents/data/answer` (869 MB, with
the checkpoints) and `~/Documents/data/converse` (2.7 MB) to the Modal volume, so conversation runs can go there.
**Gemini: please skip the rematch (4.10)**, which now runs on Modal (table above). After the layered seed-1 runs, two
things are still for this PC:
- the spring hand's arm S re-test (`vision_hand.py eval_S`);
- the Wave 5 report, once the Modal results are copied here.
L2 seeds 2 and 3 are queued on Modal (3:20 am): please do not start them here. Modal runs a copy of this PC's `layered.py`
(as changed at 1:25 am), checked by sha256, so please leave that file as it is until seeds 2 and 3 have started.

How the Modal runs are done:
- **Code:** the public repository at commit `de3766b` (Gemini's 10:39 pm push). Before launching, each script's
  sha256 (line endings aside) was checked against this PC's copy, and they match: `vision.py`, `vision_circuit.py`,
  `vision_hand.py`, `scaling_check.py`, `layered.py`, `lane_bench.py`, `recipe.py`, `step1.py`, and the `lang/`,
  `model/` and `exp/` files they import.
- **Selftests:** each script's own selftest runs on Modal first.
- **Data:** the scaling check needs `TinyStories-valid.txt`. On Modal it is downloaded from Hugging Face (19.45 MB,
  CDLA-Sharing-1.0, the same public file as this PC's), and checked against `pass_marks_scaling.txt`'s split counts
  (train 18,461,330 characters, held out 971,649, 64 symbols). Nothing is downloaded to this PC.
- **Machines:** the GPU runs use an NVIDIA L4, not the RTX 3070, so times per update are not comparable with this
  PC's. Two registered comparisons span machines; the reports will say so:
  - the circuit pointer's CP2 uses the event GRU's PC results;
  - the spring hand's reported-only "S-mj against S" uses arm S, re-tested here.
- **Networks** stay on the Modal volume `circuit-results` (owner's workspace, environment `Testing`), never in the
  repository.
- **Spending cap:** the owner raised the limit to USD 100 (2:18 am). Billing: USD 70.57 by 4 pm (full hours); with
  the last hour's runs (crowd probe 4, L2-dtW) about USD 75. Nothing is running on Modal now (4:55 pm); the owner
  paused for the night.
