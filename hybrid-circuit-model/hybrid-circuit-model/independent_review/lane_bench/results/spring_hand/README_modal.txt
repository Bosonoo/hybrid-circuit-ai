SPRING HAND, PART A: RESULTS FROM MODAL (12 December 2026, about 2:50 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_spring_hand.txt (11 Dec, 3:37 pm).

WHAT RAN
- vision_hand.py, arms S-mj (speed control, minimum-jerk teacher) and H (spring hand, K = 50/s), seeds 1, 2 and 3.
- Six runs on one Modal NVIDIA L4, started about 12:50 am and finished by 2:35 am, all with exit 0 (1.6-2.1 s an
  update).
- Arm S (the existing speed-control runs, re-tested) is the PC's job: `vision_hand.py eval_S`.
- modal_digest.txt was made on Modal from the six test files and copied here with its sha256 checked
  (6d4a7611d072ff69..., 1,436 bytes). The full test and training files stay on the Modal volume circuit-results,
  under spring_hand/test and spring_hand/train.

MARKS
- H0 (the hand can be driven): PASS (the selftest on 11 Dec, before training).
- H1 (the spring hand points as well): PASS on every seed. V2 99.5-99.7%, V1 after the stop 0.40-0.44 px,
  V3 98.6-98.9%.
- H2 (smoother on noisy lines): FAIL on every seed. At 2% output noise, the spring hand's median dimensionless jerk is
  4.8, 12.6 and 9.7 times speed control's (the mark asked for half or less). Its V2 stays at 98.8% or more.
- Predictions were H1 70% and H2 80%.

WHAT IT SAYS
- Both ways of moving the pointer can point and stop well.
- The spring hand turns noise on its lines straight into position jitter, because its springs are fast (20 and 40 ms).
  Speed control smooths the same noise into a slow wander. So the reason for the spring hand (smoother motion when the
  outputs are noisy) does not hold here.
- Speed control taught by the minimum-jerk teacher moves in clean bell-shaped reaches (bell 0.83). The spring hand
  network reaches 0.30.
- A constant 2% offset breaks both (the cursor drifts 14-17 px in stretches with no target). The spring hand keeps
  more hits under the offset (30-54% against 10-21%).

WHAT IS LEFT
- The declared revision (K = 100/s) does not apply: it was only for an H1 failure caused by a lagging hand.
- Part B (the circuit spring hand) was allowed if H0 and H1 passed, after the circuit pointer's first version. Both
  passed, but H2's failure removes the main reason to build it. The owner can decide whether it still runs.
- Arm S's re-test on the PC completes the reported comparison (S-mj's bell against S's).
