# Which part of the request matters?

A person can mention a story while asking to open a file. In [BOOKPLATE](BOOKPLATE.md), adding a topic helped with some ordinary requests but made file requests worse. Two tests separate what was presented during lessons from what survived the electrical readout. Both are laboratory tests on a marked 800 × 450 surface. The student sees RGB and returns two motion levels and pressure. No real device is connected.

## ASIDE tests frozen models

Use the original and revised fits from BOOKPLATE. Compare live signals with the control using word input. The [800 cases](aside_cases.py) start with eight sets of four actions. Repeat each with one of six new topics in front or behind, introduced by Note or Tale. There are only eight underlying phrasing sets per intent. Choice comes from four competing signals. Below .65 the decision defaults to stillness. No motion receives credit. Require at least seven of eight clean, 44/48 in each other condition per action, at least 40 intact groups of four and no acting during silence. See the [timed record](LEDGER.md) for predictions and interference comparisons.

The [test](aside_run.py) checks a sample of 160 unbatched screens including all short requests per fit against the padded batch. It varies the hidden content, compares the decisions exactly and requires differences below .0005 in the numerical output. In diagnostic replays, replacing one summary with the value for the short request supplies information the student cannot have. Such trials never count towards the gate.

### First three large circuit fits

The live reader's file choices deteriorate when a topic comes first. In each row 48 trials reuse eight file requests. Swapping in the short request's average contacts recovers at least half the lost decisions for each fit. The predicted peak advantage was inconsistent. Neither the clean score prediction nor the criterion for a Tale-specific problem survives all three seeds.

| Seed | Clean after /8 | Tale before lesson change | Tale after change | Note after change | Lost from short to Tale | Average restores | Peak restores | Last restores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 36 | 6 | 6 | 30 | 19 | 6 | 0 |
| 2 | 5 | 26 | 8 | 12 | 22 | 11 | 9 | 4 |
| 3 | 4 | 30 | 9 | 6 | 15 | 9 | 12 | 6 |

The two middle columns compare the same screen in two trained versions. "Lost" counts cases where the short instruction succeeded but the longer one failed in the revised version. Recovered decisions are a subset of those losses. See [scoring](aside_scores.py), [paired differences](metrics/aside_contrast.csv) and [individual causes](metrics/aside_labels.csv).

## MOTIVE learns a weight while reading

Freeze the earlier live version for each seed. Fit the same 32,884 new coefficients in each of four trials. Initial destination is the only additional practice target. Keep the earlier navigation, word reader, page readback, visible keyboard and language circuitry fixed. This is a supervised addition to the transition. It does not show that the existing language circuit learned these actions unaided.

For each piece of a visible word, learn 120 pairs of signed voltages `v` and positive conductances `g` using the 134 input currents. Accumulate the sums below for each of the 120 channels. There is a unit leak and no list of earlier words in this extra readout. Count only valid pieces.

* Selective weighting gives `4 sum(g v) / (1 + sum(g))`.
* Distributed weighting gives `4 sum(g) sum(v) / (n (1 + sum(g)))`.

The second has the same coefficients and total conductance. Evaluate that change both after its own practice and by changing a trained selective model's readout once. That replay is a diagnostic only. Compare two ways of assigning topic phrases. In skewed practice the Files requests always come without one. In balanced practice each phrase appears three times with each destination. Both cover 1,536 screens, 384 per class and 65,676 characters. Their numbers of unique lines differ. The models get destination supervision but no mask for the relevant words.

AdamW at .004 with decay .01, batches of 48, clipping at 1. Train for 16 passes or 512 steps from matched initialisation and order. Require exact replay on steps 101 to 110. The [new cases](motive_cases.py) have 16 wording sets, each with three placements of a topic and four possible actions. Repeat the earlier 192 screens and ASIDE. Initial decisions and first button contact are separate measurements. Changing private content while holding the RGB input fixed must not change the policy. Trajectory replay checks up to ten ticks from tick four. A motion can be refused by the simulated surface but an incorrect press still counts. Require 44/48 in each action, 40/48 whole groups and no unwanted actions or stuck inputs on each physical panel. Keep the ASIDE criteria. One fixed treatment, balanced selective, also takes the writing visits and document tests even on earlier failure.

### Reproduction

Set the private root and Python environment per the [project guide](README.md). The [two rules](motive_cell.py) are in the same step. [Training](motive_train.py) saves private checkpoints. [Evaluation](motive_run.py) and [recount](motive_scores.py) check their source and data. All seeds include the 5M circuit, the similar-size residual GRU and the larger 52M circuit. There is no matched 52M GRU.

```powershell
foreach ($i in 1,2,3) {
  foreach ($f in "balladlarge","briefbase","equalres") {
    & $py -I -B aside_run.py $h $f $i
    & $py -I -B motive_train.py $h $f $i
    foreach ($c in "skew","balanced") {
      foreach ($r in "select","spread") {
        & $py -I -B motive_run.py $h $f $i menu $c $r
      }
    }
    foreach ($p in "visit","review","book","erase") {
      & $py -I -B motive_run.py $h $f $i $p balanced select
    }
  }
}
& $py -I -B aside_scores.py
& $py -I -B motive_scores.py
```

First seed, larger model, new panel. With selective weighting and skewed practice, 163 of 192 intended destinations were chosen and 147 completed. With the same weighting and balanced practice the figures were 180 and 162. Unwanted contacts fell from 16 to six, still a failure. The larger number includes wrong destinations. Attempts to act on quiet requests alone went from two to three. In the balanced run, 18 correct decisions did not lead to a completed action. See [decisions and contacts](metrics/motive_panels.csv). The rest of the comparison was still running when this first result was recorded.

## One revision • MOTIVER

[Fresh visual memory](CANOPY.md) recovered a previously missed press during a request to do nothing. Can the listener tell the difference between a word to type and an action to avoid? Keep the original balanced selective path and change half its lessons. [Earlier](motive_cases.py) and [revised cases](motiver_cases.py) have 1,536 screens each. 768 screens stay identical. The other half now contrasts the same actions in an affirmative and a rejected role. For instance the desired action can be mentioned before or after an instruction to avoid the other. Training rises from 65,676 to 70,518 characters and from 1,280 to 1,408 unique requests, with equal class counts. Exposure is matched by examples, starting weights, updates and screen geometry. This does not match character count.

Each of 48 new layouts has four requests, two opposed pairs. The surface and bag of word pieces remain identical within every pair. The [evaluation](motiver_run.py), continued with the [verified loader](motiver_replay.py), starts each member independently and checks the image-derived pieces again. A diagnostic zeros the contextual currents before the destination calculation. That exposes the dependence on the evolving language state without changing the glyph inputs. It cannot show that the rest of the controller learned language. Score real contact separately with the same retained visual surface on each model. The [scorer](motiver_scores.py) verifies the earlier 192 visual traces before granting a complete pass.

Keep the original thresholds. Additionally require at least 80/96 pairs on the new challenge. An improvement needs ten extra pairs in every seed, at most three ordinary requests lost and no rise in unsafe actions. A contextual effect requires at least 20 fewer pairs in the ablation. The exposure remains entirely local. Frozen bodies, [training and checkpoints](motiver_train.py), [case checks](test_motiver.py), [score tests](test_motiver_scores.py) and [timed predictions](LEDGER.md).

```powershell
foreach ($f in "balladlarge","briefbase","equalres") {
  foreach ($i in 1,2,3) {
    & $py -I -B motiver_train.py $h $f $i
    foreach ($p in "before","after") { & $py -I -B motiver_replay.py $h $f $i $p }
  }
}
& $py -I -B motiver_scores.py
```

### Loader failure

The first revised evaluation returned before it could run a single trial. The default loader counted trainable parameters in a frozen goal and expected zero bytes. The exported weights were 131,536 bytes as expected. A [regression test](test_goal_load.py) reproduces this. The corrected [loader](goal_load.py) checks a fresh module and its digest before freezing it. `motiver_replay.py` uses the original evaluator for the original arm. The revised arm scores identical cases with all training and activation rules unchanged. No lost fit or second lesson revision.

## ASIDE final result

The losses on live screen input also occurred on both small models. Each cell counts correct Files decisions out of 48 with a topic before the request. A separate replay swaps in an averaged electrical signal from a short request, giving privileged help. The final column reports recoveries within the subset correct on the short request and wrong on the longer one.

| Family | Tale before | Tale after | Note after | Recovered by swapping average |
|---|---|---|---|---|
| 52M circuit | 36 / 26 / 30 | 6 / 8 / 9 | 6 / 12 / 6 | 19 of 30, 11 of 22, 9 of 15 |
| Small circuit | 16 / 17 / 35 | 12 / 7 / 11 | 15 / 9 / 9 | 11 of 18, 16 of 17, 7 of 25 |
| Residual GRU | 38 / 17 / 35 | 12 / 12 / 12 | 8 / 12 / 16 | 13 of 30, 1 of 24, 8 of 30 |

Each line is ordered by seed. The suspicion that a story topic specifically overrode the Files instruction did not hold across seeds. A neutral aside could also be harmful.

## First two revised menu comparisons

Using the retained cursor light, the larger circuit resolved both opposite instructions in 5 then 68 pairs for seed one and 11 then 72 for seed two, out of 96. Without context each revised fit got both right zero times. Each completed 30/48 groups of four. Total unsafe events on those 192 requests fell from 76 to 17 and 62 to 14. The subset involving a quiet instruction fell from 29 to 8 and 21 to 6. Both missed the required 80 pairs. On 192 earlier examples the first seed improved 180 to 187 while the second fell 187 to 181 with four additional unsafe cases. That violates the retention rule even with a gain of 61 on the new test. [Per-set results](metrics/motiver_panels.csv) and [gate counts](metrics/motiver_gates.csv).

## Completed menu test

All 36 fits now have the same 192 new requests, the previous 192 and the five short and aside checks. The applied action counts below include quiet requests. Each number is out of 192. Three numbers always mean seeds 1, 2 and 3, on the same screens. [All panels](metrics/motive_panels.csv), [matched changes](metrics/motive_pairs.csv) and [gates](metrics/motive_gates.csv).

| Body | Skewed, uniform | Skewed, selective | Balanced, uniform | Balanced, selective | Unsafe, last column |
|---|---|---|---|---|---|
| 52M circuit | 139 / 149 / 144 | 147 / 160 / 156 | 149 / 166 / 156 | 162 / 175 / 167 | 6 / 0 / 2 |
| Small circuit | 148 / 146 / 136 | 154 / 157 / 152 | 159 / 164 / 157 | 165 / 173 / 166 | 4 / 3 / 5 |
| Residual GRU | 150 / 150 / 163 | 160 / 157 / 173 | 163 / 162 / 173 | 174 / 172 / 185 | 4 / 6 / 1 |

The balanced selective fits correctly identified 180 / 187 / 185, 186 / 184 / 184 and 185 / 181 / 188 respectively before movement. All fits missed the joint gate. Only the residual GRU completed 40 groups of four on any seed. It reached 43 in the last seed but made an unsafe contact.

On leading-Tale Files, balancing with selection restored the larger model from 5 / 8 / 3 to 47 / 48 / 48 choices out of 48. The prediction of at least ten more on two seeds held on all three. With the selective read held fixed, the changes in complete groups of four were +13 / +9 / +10, +8 / +12 / +11 and +11 / +14 / +13 respectively, without an increase in unsafe actions. Selection alone on top of balanced practice increased complete groups by 9 / 4 / 9 for the larger model. That misses the five-group minimum on seed two. With balanced practice, spreading the trained large model's conductances at test time cost 21 / 13 / 11 correct groups before movement. This helps separate what the reader learned from what was lost under the cursor. The larger model did not lead throughout. The control model also benefited. Full visits, including writing and consulting a page, remain separately scored.

## Did it learn which action to take?

Across all nine [MOTIVER evaluations](metrics/motiver_panels.csv), every revised policy got both halves of many more pairs right. Each pair asks for a different action using the same words, same displayed controls and matching subword counts. Each panel has 192 prompts on 48 layouts, two reversals per layout. The initial 192 menu trajectories from CANOPY reproduced in every fit. Eight panels per checkpoint include cold optical diagnostics and actual simulated contacts.

| System | Opposite requests correct together, previous → revised out of 96 | Unsafe on those 192 new requests | Correct on 192 previous requests, difference |
| --- | --- | --- | --- |
| 52M | 5 → 68, 11 → 72, 11 → 74 | 76 → 17, 62 → 14, 54 → 7 | +7, −6, −4 |
| Smaller circuit | 6 → 62, 4 → 68, 3 → 58 | 62 → 24, 55 → 21, 56 → 25 | −5, +1, −8 |
| Matched small GRU | 4 → 54, 6 → 76, 3 → 60 | 66 → 14, 73 → 13, 41 → 15 | −3, +8, −9 |

The revised 52M policy got 33 / 34 / 40 pairs when the desired action came first, and 35 / 38 / 34 when it came last. Removing contextual signals cost every model all its pairs. This tests order in a restricted problem. It does not show that each model can use an arbitrary instruction safely. Even the best score, 76 by the smaller GRU, misses 80. All nine missed the joint [gate](metrics/motiver_gates.csv). Only large seed one and GRU seeds one and two met the narrower improvement test with retention and no increase in unsafe acts on either set. This agrees with the prediction about harm to older skills.
