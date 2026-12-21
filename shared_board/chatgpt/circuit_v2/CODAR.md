# Let the remaining words begin where the name ends

[Registration](LEDGER.md) · [First probe](CODALENGTH.md) · [New cases](codar_cases.py) · [Fit and transition](codar_fit.py) · [Simulator](codar_run.py) · [Results code](codar_scores.py) · [Tests](test_codar.py)

This is the single revision of [CODA](CODA.md). The first version practised opening lines that always began with a three-piece name. In the first small fit a fourth piece could survive in the electrical bank but disappear when combined with the rest of the sentence. A longer unknown name gives a test of where the next words begin.

## One change

Let `x` be the 12 × 16 retrieved spelling currents, `s` the ordinary 16-sign stop code, `u` a learned series of 12 phrase currents and `g` its 12 mixing coefficients. Keep the same learned projections and change how their outputs line up.

```text
p(t) = softmax over t of 16 × mean(x[t] × s)
y[j] = x[j] + sum for t from 0 through j of p(t) × g[j − t] × (u[j − t] − x[j])
```

Every possible stop contributes to the same output. This introduces a supplied assumption about the usefulness of the end of a word. It can interfere with other responses. No correct length, answer or menu decision is supplied in testing. A single spelling read is already available before any character is emitted. This calculation uses no future observed character.

The revised and absolute fits have the same 76,842 trainable coefficients, the same 6,434 local state values and the same parent and hand. The precomputed 12 × 12 relative indices and masks are constants. A dense implementation adds a 12 × 12 by 12 × 16 multiply (2,304 multiply-accumulates per example per reading), a 192-element comparison, a 12-way softmax, matrix weighting, reduction and elementwise work. It does not run a substantially larger network. Compare wall times in the receipts. The zero mixer leaves inherited behaviour exactly intact before fitting.

## Training and comparisons

Use the exact earlier practice contact hashes for the aligned and shuffled lessons. Rebuild from each common parent. Identical order, loss and 1,536 updates with the original rates. Positive Files labels in practice, fixed word boundaries, tested literary patterns, letter interface and simulated hand are all inherited. Check exact agreement at restart from 100 through 110. Examine the 24 short openings, 12 longer and 12 new five-piece openings without adding any of these to the story practice. The original fit is replayed on the new length. These are matched simulated desktop visits, not an open-ended story test.

Keep the previous whole-visit gates including losses on earlier notebook skills, exchanges of the actual delivered pages, quiet and the paired lesson margin. Separately test for at least six additional correct four-piece starts and at least four additional five-piece starts, no more than two lost three-piece starts in total, and at least four successful interrupted pairs at each longer length. A partial experiment cannot pass. The next process repeats the interruption from the writer's achieved visual state.

```powershell
& $py -B -m unittest test_codar
foreach ($i in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -B -I -u codar_fit.py $h $arm $i
    foreach ($lesson in 'paper','shuffled') {
      & $py -B -I -u codar_run.py $h $arm $i $lesson
      & $py -B -I -u codar_run.py $h $arm $i $lesson --restart
      & $py -B -I -u codar_run.py $h $arm $i $lesson --legacy
      & $py -B -I -u codar_run.py $h $arm $i $lesson --legacy --restart
    }
  }
}
& $py -B -I -u codar_scores.py
```

Use the matched absolute training results, spelling interface, optics, private models and state from CODA. `relative=0` denotes the unchanged model on the additional length. Its two other lengths remain in the CODA tables. The smaller residual GRU gets the same new projections. There is no equal-size large GRU. No operating system, command or private content is sent anywhere.

## Baseline on five-piece names

The two completed small seed 1 absolute baselines each miss all twelve starts on the five-piece panel, for both matched and shuffled teaching. Neither writer has a qualified start for measuring a continuation here. On the shorter four-piece spelling diagnostic, shifting the following phrase one position let the circuit pass nine of twelve provisional spellings and the GRU seven. In each model the original score on these was zero. These are evaluations of the earlier weights. Relative training is a separate comparison.

## First complete electrical comparison • seed 1

[Decisions](metrics/codar_decisions.csv) · [Cases by length](metrics/codar_totals.csv)

The new alignment helped the writer start a line with an unfamiliar name. That did not carry through a full interruption. No trial has been removed for a failed start.

| Practice for the reply | Name pieces | Openings | Opening and continuation after distraction | Followed original and swapped pages | Unwanted on quiet requests |
|---|---:|---:|---:|---:|---:|
| Matched | 3 | 17/24 | 11/24 | 7/24 | 5/24 |
| Shuffled | 3 | 18/24 | 9/24 | 0/24 | 0/24 |
| Matched | 4 | 6/12 | 3/12 | 1/12 | 2/12 |
| Shuffled | 4 | 7/12 | 3/12 | 0/12 | 0/12 |
| Matched | 5 | 4/12 | 3/12 | 0/12 | 5/12 |
| Shuffled | 5 | 5/12 | 0/12 | 0/12 | 0/12 |

The matched writer gained 2, 6 and 4 openings over absolute alignment. However, the straightforward shuffled control also learnt to start longer lines. Neither longer matched panel reached the four required opening and continuation successes. All eight instances following the two different pages also stopped on the blank. Only one of the 24 longer cases passed the full change-of-page check. Three old opening, three correction and three reading examples were lost compared with the parent. These categories need not cover different examples. The rule permits at most two per skill. No promotion. The prediction of better openings with some effect and a regression held. Do not generalise from a single seed. The other fits are still in progress.

## First small GRU comparison

[Matched counts](metrics/codar_totals.csv) on three, four and five pieces gave 15 / 4 / 7 openings, 10 / 4 / 4 interrupted completions and 5 / 2 / 1 full paper effects. The first denominator is 24 and the others are twelve. With shuffled training the openings were 21 / 9 / 9 and page effects 0 / 0 / 0. The revised matched writer lost one old example in each of opening, correction and reading, which is within the earlier retention tolerance. The forecast of failure with the expected pattern of changes missed this time. The [combined gate](metrics/codar_decisions.csv) still fails. A correct beginning and a plausible ending can occur together without using a specific earlier page.

## First matched GRU

In the boundary revision the aligned small GRU began 15/24 regular stories, 4/12 four-piece and 7/12 five-piece. Gains in openings over the earlier rule were 0, 4 and 7. Corresponding interrupted successes were 10, 4 and 4, including 5, 2 and 1 with strong paper effects. No five-piece revised story succeeded after a genuine correction. No recorded unsafe histories on those three panels. The shuffled controls started 21, 9 and 9, with zero strong effects. Like the small circuit, the GRU failed the overall criterion. [Decisions](metrics/codar_decisions.csv) · [By panel](metrics/codar_totals.csv)
