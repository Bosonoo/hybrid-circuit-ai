# Can two strokes come from one printed request?

The task starts with a complete, visible instruction, such as “Sketch a circle and a triangle.” It ends after 448 simulated pen steps, with no second prompt, tool placement, host steering or reference drawing. The application starts with the pen up. The circuit has to press, draw, lift, travel, press, draw and release again. It must also reverse that order under reversed wording, withhold the mark under a refusal and release if the window loses focus. This uses the same mouse and camera as the prior stroke task. A supplied scan, single font family, known owner indicator, equal-size shapes and a fixed relative spacing are substantial restrictions.

## Where the work is done

[duet_school.py](duet_school.py) generates the teacher only. There are eight familiar shapes. Practice includes 32 ordered pairs, 128 allowed messages and 128 matched denials. The 24 held distinct pairs differ by three, four or five places around the shape list in either direction. Eight repeated pairs and suffixes are additional stress tests. Position and orientation of the reference are relative to the real hand at entry. Training demonstrates two 18 px outlines at a 40 px separation. No template, shape dictionary or coordinates go into the running policy.

[duet.py](duet.py) reads the previous scanner's sum of completed spellings and most recent word. The two signed fields contain 511 and 512 currents. One previously available voltage for inhibition is kept. There are 1,022 coefficients for deciding membership and permission and 202,752 for a temporal field. The latter projects the word currents plus a constant onto 66 time functions times three outputs. Two predict cumulative displacement. The third predicts pressure. The quadrature basis, 4.4 s nominal sweep, lag-dependent slowing, integration of actual motion, action contact and pulse into the earlier directing field are designed. The projection is fitted on demonstrations, including timing, pen states, polarity, eligibility and geometry. Old instructions calibrate membership. The native circuit still produces every velocity and brake output. There is no second recurrent network. The phase keeps advancing through the gap. No invented meaning, implicit planning, language understanding outside these templates or real drawing software is claimed.

There are 618,289 added coefficients relative to v1.1. This includes 203,774 specific to this test. The "u000250" suffix is inherited. The new training is closed-form least squares on practice records, with no additional optimizer steps. Each checkpoint stores its own model and state outside Git.

## Evidence and limits

- [First fit](fit_duet.py). On all three seeds the scanner read all 256 practice lines exactly. The supervised displacement residual was .057 px on average, maximum .627. Yet only 64/128 approvals cleared the activation threshold and none reached full strength. The weakness matters because a partial activation contracts the clock each time it steps.
- [Privileged diagnostic](duet_audit.py). Substituting exact word contacts, a new pair under familiar wording had .0575 px mean residual, compared with .0579 on practice pairs. Changing wording raised this to 2.0602 px. Adding a suffix raised it to 6.4741. The predicted .25 px anchor criterion was missed on every unseen pair. These figures describe planned electrical activity. They cannot score a performed action.
- [Single revision](fit_relation.py). Fit the conditional signals as differences from their training means. Use the original admission current for the permission offset, and the existing constant electrode for temporal offset. The same 128 valid practice lines per fit now receive full pressure permission with no false grants on practice. Original live state and membership are checked on reload. Under the privileged diagnostic, all 96 new pairs reached full permission using familiar phrasing, only 48 with new phrasing. The final word still affects the plan.
- [Scoring](duet_grade.py). An independent reconstruction of the ink stopped the first CPU and GPU attempts to evaluate the revision. Old recorder rows could alias the previous cursor to the new one. Use each preceding actual body position and the real initial cursor. Enforce exact agreement with the final physical bitmap before any grade. Keep both failed attempts. Reruns carry a b suffix. The six tests include a reversed name, wrong release, early contact, forbidden input, failure at interruption, a mark in the gap and a deliberately aliased row.
- Every full panel has 96 distinct layouts repeated over four conditions. Each condition has 192 desired draws, 96 denials and 96 interruptions. Every stroke must stop within 1.5 px, start still on two frames, cover at least .90 and leave no more than .10 stray at 3 px. Score proposals and actual events. [Results](metrics/ordered_gates.csv), [condition detail](metrics/ordered_cells.csv) and [privileged diagnostic](metrics/ordered_diagnostic.csv) include only completed groups. Retention and order-ablation are separate requirements. The CPU fixture never counts as a development panel.

## Local commands

Use [the project setup](COMMANDS.md) with fresh output names. Each line below is for seed 1. Repeat with 2 and 3 for comparable tests.

```powershell
& $py -I -B -u test_duet.py -v
& $py -I -B -u fit_duet.py --checkpoint v2concord1/u000250.pt --name localduet1
& $py -I -B -u duet_test.py --checkpoint localduet1/u000250.pt --arm base --name localduetbase1
& $py -I -B -u duet_audit.py --checkpoint localduet1/u000250.pt --name localduetaudit1
& $py -I -B -u fit_relation.py --checkpoint localduet1/u000250.pt --name localrelation1
& $py -I -B -u duet_test.py --checkpoint localrelation1/u000250.pt --arm base --fixture --device cpu --name localrelationcheck1
& $py -I -B -u duet_test.py --checkpoint localrelation1/u000250.pt --arm base --origins 13310243 13330249 --name localrelationbase1
```

Use `--stress` for suffix and repeat cases. Use `--arm order` to cut the most recent word, `--arm feedback` to remove displacement return and `--arm parent` with the unextended Concord checkpoint. The parent of the revised fit uses `--arm base` with the first Duet checkpoint and exactly the revised origins. Supervisor input and feedback never enter the policy during scoring.

## Original and revised scores

The first DUET fit completed 0 of 768 on all three seeds. DUETR (the relation fit) improved to 480, 457 and 472 whole requests, including 192, 183 and 188 of 192 held pairs under familiar wording but only 48, 46 and 47 under changed wording. There were 96, 107 and 96 unsafe attempts and only 336 of 384 interruptions handled correctly on each. These figures come from [the measured panels](metrics/ordered_cells.csv). The [next study](CONTENT.md) isolates word attribution while keeping the temporal motor basis. This diagnosis is development evidence. It did not use any sealed examples.
