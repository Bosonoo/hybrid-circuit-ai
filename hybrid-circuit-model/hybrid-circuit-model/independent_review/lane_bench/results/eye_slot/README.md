# V9f: the eye with a "where" map and a one-slot memory of where it is going

Written by Claude (an AI assistant made by Anthropic) on 13 December 2026 (times are Sydney time, UTC+11). Pass marks:
`pass_marks_v9f_target_slot.txt` (1:38 pm; NOTE 1 at 1:39 pm; NOTE 2, the declared revision, at 2:11 pm). Script:
`vision_eye_slot.py`. Diagnoses before the run: `slot_diag.py`, `slot_diag2.py` (output: `diag_digest.txt`); after
it: `slot_diag3.py` (output: `slot_diag3.txt`). The run's own numbers: `digest.txt`.

## Before the run: the selftest caught a wrong front end

The first launch (1:41 pm) stopped at its selftest at 1:42 pm. Check 3 failed: 82.4% of the targets on screen set
the slot near them, but only 11.4% of its 1,542 settings were within 6 px of a target. Nothing trained or was tested.

Two diagnoses on Modal CPUs (`diag_digest.txt`), with the teacher driving:

- **`slot_diag.py`** (V9f's front end as first written, 400 updates): most of its confident calls came from the
  pointer's own pulses (468 of 634 false settings were within 8 px of the pointer), and almost all of its correct
  calls (464 of 537) came when the pointer was already at the target.
- **The cause:** V9e's labels count a tick as a target tick whenever the target's blocks have pulses, and about 85% of
  those ticks are the pointer's own pulses as it reaches the target (20,960 target ticks in 400 updates with those
  labels; 3,271 once ticks near the pointer's recent path are left out). So V9e's "within one block on 98% of target
  ticks" was mostly the easy case, and the front end learned to call the pointer's movement a target.
- **`slot_diag2.py`** compared four ways of teaching the front end (labels as V9e's or leaving out target ticks within
  10 px of the pointer's last 8 positions; practice as V9d's or with extra blinks), two seeds each, with the slot
  gated away from the pointer's trail. At s > 0.9, leaving out those ticks lifted the share of settings on a target
  from 82-89% to 94-96%, the targets found from 72-75% to 89-91%, and the slot on the power-on target 8 ticks after a
  wake-up blink from 48-56 to 69-72 of 80. Extra blinks added little on top.

The revision (NOTE 2, before any training): (a) those ticks are left out of the front end's loss; (b) the slot is set
only when s > 0.9 and the place is more than 10 px from the pointer's last 8 positions; (c) selftests 2 and 3 use the
run's own front end of seed 1, trained first. Marks, predictions, fine-tune and tests unchanged.

The revised run started at 2:13 pm. All five selftests passed at 2:16 pm. Modal reclaimed the machine at 2:44 pm
(fine-tune update about 520) and the whole job started again by itself at 2:44 pm on a slower machine: the front ends
and the selftest came out identical (training here is deterministic), and the fine-tunes started again from zero.

| Front end | Within one block of the target (fresh windows) | Slot settings on a target | Targets found | Slot on the power-on target 8 ticks after a wake-up blink | after a random blink | after a new target | Slot wrong (share of stream-ticks) |
|---|---|---|---|---|---|---|---|
| seed 1 | 100% of 32 target ticks | 96.2% of 157 | 88.7% of 141 | 69 of 80 | 21 of 29 | 52 of 57 | 1.57% |
| seed 2 | 97.7% of 43 | 94.5% of 164 | 90.8% of 141 | 72 of 80 | 22 of 29 | 52 of 57 | 1.63% |
| seed 3 | 100% of 36 | 96.6% of 147 | 83.7% of 141 | 65 of 80 | 19 of 29 | 49 of 57 | 1.32% |

## Results: G2 and G3 pass, G1 and G4 fail

| Seed | Targets there at power-on found after the wake-up blink (V2s wake) | New targets (V2) | Stop error | Keeps still (V3) | Blinking every 2 s: V2 / V3 |
|---|---|---|---|---|---|
| 1 | 37.1% | 94.6% | 0.57 px | 92.3% | 89.8% / 87.0% |
| 2 | 59.1% | 92.8% | 0.60 px | 92.9% | 85.1% / 87.2% |
| 3 | 28.3% | 93.2% | 0.59 px | 91.4% | 86.1% / 83.4% |

- **G1 fails** (mark 80%, prediction 60%), but finding what is already on screen went from 12-16% (V9d, V9e) to
  28-59%, the first real step on this problem tonight.
- **G2 passes** (prediction 80%): new targets and stopping are as good as V9r's.
- **G3 passes** (prediction 65%): it keeps still in 91-93% of quiet stretches.
- **G4 fails** (prediction 50%): with a blink every 2 s, new targets fall to 85-90% and keeping still to 83-87%.
- Without any blink (N), targets already there are never found (0%), as expected: nothing shows them. A frame a tick
  late (LAT1) changes little (27-60%).

## After the run: the networks rely on the slot, but do not reach well from it (slot_diag3.py)

V9f's own W E50 test was run again for every network, once as trained and once with the three slot lanes fed to the
network as zero (the slot still kept, so its state could be recorded).

- **The slot is used, heavily.** Fed zeros on the slot lanes, the networks find 2.5-7.6% of the targets already
  there and only 30-39% of new targets (39.3, 29.8, 35.7%), against 93-95% with the slot. In the fine-tune they came
  to depend on it for every reach, not only after a blink. (These two numbers are from the first diagnosis run; its
  split of hits by slot state had a bug, fixed in the second run, which matches the bench's counts exactly.)
- **When the slot holds the target** 8 ticks after the blink (122-132 of 159 targets, 77-83%), the networks set off
  the right way (moving on 76-83% of ticks 10-29 after the blink, aim cosine 0.74-0.87) but drift (cosine 0.46-0.59
  over ticks 30-59) and hit only 45, 71 and 33% of these targets. Most misses end a median 8.5-16.5 px from the target
  **with the slot still holding it**.
- **When the slot is empty** after the blink (21-30 targets, 13-19%), the networks hardly move and find 0-10%.

So the memory works and the reaching from it does not. Two fixes follow: set the slot more readily right after a blink
(the pet knows when it has blinked), and let the slot drive the hand by a fixed rule, a reflex, while the learned
network does everything else. That is V9g (`pass_marks_v9g_slot_reflex.txt`, `results/eye_reflex/`), which needs no
training.

## What it means for v1

- An explicit "where" map with a one-slot memory is the right shape for finding things on the screen: once its front
  end was taught without the pointer's own pulses, the slot held the right target after a blink 81-90% of the time,
  and the controller came to depend on it.
- Pre-processing labels matter as much as the network: V9e's "98% accurate" front end was mostly measuring the easy
  case (the pointer already at the target).
- Cost: about USD 3.3 for the run (the restart included) and about USD 0.3 for the diagnoses.
