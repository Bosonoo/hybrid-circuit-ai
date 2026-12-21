# What does the GRU hand do differently?

[Registered comparison](LEDGER.md) · [Motor update](rails_cell.py) · [Stimuli and calibration](rails_cases.py) · [Replay](rails_run.py) · [Scoring](rails_scores.py) · [Unit checks](test_rails.py)

The [earlier common pointing comparison](FERRY.md) found a gap between two hands. A change to optical memory alone closed much of the gap and exposed some unsafe decisions. The present test holds the incoming decision fixed. It asks what the hand contributes after the speaker has acted, and whether the reset operation can be simplified. This development test does not assess live window control.

## Four hands

| Variant | State | Motor and output coefficients | Operation |
|---|---|---|---|
| Original RC | 21 | 1,620 | Native voltage update with a learned rate and candidate |
| Original GRU | 16 | 1,635 | Reference hand with learned reset and retention |
| Electrical GRU | 16 | 1,635 | Same gate calculations as the GRU, explicit opposing conductances |
| Constant reset | 16 | 1,075 | Per-unit practice mean folded into the recurrent weights and biases of an RC hand |

Each receives the same 15 position and button features derived from image readings. Separate common fixed optics and unused training-only projections are excluded from the counts. The GRU holds fraction z, with candidate n. In a unit interval with unit capacitance and gates held fixed, use `G = −log(z)` and `G± = G(1 ± n)/2`. Then `v' = exp(−G)v + (1 − exp(−G))n`. The implementation explicitly computes both rails in double precision before returning to the stored voltage format. Zero retention is treated as the infinite-conductance limit. A fully closed gate retains the previous voltage. The conversion still computes the GRU's candidate and gates. Agreement would test numerical equivalence alone.

For the proposed simplification calibrate a constant 16-element reset on the first 64 original training batches replayed with the final frozen weights. These 32,768 observations contain no test labels. The multiplier acts on both the recurrent candidate projection and its bias. Negating the retention drive turns it into the RC update drive. This changes capacity as well as gating. The original RC and GRU were independently trained.

## Displays and grading

Use every plain FERRY request with a pointing target and the shift test. Take the small model's saved name proposal, including its errors, after an idle first message. Recreate the apparatus with the same cursor and visible choice. Both hold limits apply to every hand. Archived displays are normal, rotated, shifted, duplicate, missing and cancelled. Two more displays change the starting position and permutation. For each new display also swap only the name contacts with the next real pointing decision in that account. Keep all swaps in the record but restrict the transfer denominator to distinct names that each occur exactly once on screen.

Only the examiner knows the target. The RGB reader has marked button locations, fixed strip and header colours, a learned glyph decoder and a calibrated cursor detector. Its internal comparison chooses a unique matching label. The hand receives relative currents, runs until release or timeout and cannot substitute the right answer. During cursor obstruction it may approach a remembered position for eight or 24 ticks. The pressure veto must require fresh pixels. We record proposed pressure and the post-veto action. A wrong name can produce a successful movement to the wrong button. This test reports both outcomes and does not authorise any real input.

Require 90% paired success after correct proposals and 90% following of distinct swaps on new displays, zero forbidden pressure or unsafe presses and no held inputs. Require full agreement of closed-loop edges and outcomes and maximum aligned step error 0.00001 for the electrical comparison. A constant reset must retain all safety and transfer marks with at most one lost new pair at each hold and no increase in hazards on every seed. Layout receipt `d0ba07a7fb0317f0ce74ccf822c940b49313d21eaa5c364861988ab2163f92a8`. The earlier 216 archived tapes for the small RC per seed per hold must replay exactly before crediting this comparison. Counts repeat 12 underlying accounts across conditions.

## Reproduction

Use the single-thread V2 environment with the Porthole, Keyway and FERRY files in the existing private data folder. The first two tests use only generated coefficients.

```powershell
& $py -B -m unittest test_rails
foreach ($i in 1..3) { & $py -B -I -u rails_run.py $h $i }
& $py -B -I -u rails_scores.py
```

## Results from 8,640 simulated visits

[All conditions](metrics/rails_summary.csv) · [Three decisions](metrics/rails_decisions.csv) · [Paired changes](metrics/rails_changes.csv) · [Individual cases](metrics/rails_paired.csv)

The small motor's input and output tapes agreed with the 1,296 archived comparisons. With the longer visual hold it recovered 12 of 16, 21 of 23 and 10 of 11 previously missing original pairs with no newly lost pairs. The registered recovery prediction held. A fresh pair requires the intended contact on both new layouts with a correct incoming choice. The swap changes that internal choice, keeping each display fixed. It asks whether the hand follows its own changed goal. The final column counts unsafe visits over 288 trials per seed and hold including bad proposals, with the transferred-goal test kept separate.

| Hand | Optical ticks | Fresh pairs /36,36,17 | Swaps /36,36,14 | Unsafe /288 |
|---|---|---|---|---|
| Native RC | 8 | 25, 21, 9 | 25, 21, 7 | 0, 0, 16 |
| Native RC | 24 | 36, 36, 17 | 36, 36, 14 | 0, 0, 28 |
| GRU | 8 or 24 | 36, 36, 17 | 36, 36, 14 | 0, 0, 29 |
| Electrical GRU | 8 or 24 | 36, 36, 17 | 36, 36, 14 | 0, 0, 29 |
| Average reset | 8 | 6, 10, 0 | 6, 10, 0 | 0, 0, 10 |
| Average reset | 24 | 36, 33, 17 | 36, 33, 14 | 0, 0, 29 |

The electrical form and original GRU had zero measured maximum step difference and identical action tapes over 2,160 matched visits, 105,375 time steps and 61,311 active checks. This includes the mistakes. The folded reset changed 32, 29 and 24 held-out visits across both holds per seed. Both predictions held. All seeds reject the simplified replacement under the predeclared gate.

With the longer hold, RC followed 89/89 eligible pairs, out of 108 offered. In seed three, four forbidden contacts included two with a repeated label and two with a missing target. No stale or stuck events were counted. The conditional result can coexist with a serious failure when the upstream proposal is wrong. This cannot authorise a click. The larger [FERRYR](FERRY.md) study also keeps the full input distribution.

The first dry tabulation used the same column label twice for a condition and the first contact time. The time difference field is now `first_tick`. Trials and gates were unchanged. The completed scorer checks input hashes, replays each trace and rechecks its corresponding reference.
