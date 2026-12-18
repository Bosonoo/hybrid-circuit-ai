# How well can the circuit keep two deadlines?

**None of the 18 original training runs passed.** In the simpler [frozen model test](INTERVAL.md) a single repeated cue carried a precise trace of elapsed time. Here the hard part was remembering two independently requested intervals, their starts and intervening activity.

## What the examiner sees

Each visit contains two pulses carrying integers from 1 to 9. A pulse requests a delay of 200 ms times that integer. It also contains occasional flashes and positive or negative unit travel. The [recurrent cell](beat_cell.py) sees each new observation once. Its six estimates describe elapsed seconds from A, remaining seconds for A and B, sum of the integers, flash count and signed displacement. There is no elapsed-since-start field, frame number or expert countdown. Supervision at every eligible sample gives all six targets. Only the [examiner](beat_world.py) computes first crossings and deadline order. Crossing prematurely counts even if the signal later changes direction.

The three controls share 24 units, 2,526 coefficients, the same initial arrays, explicit duration, events, target scales, optimizer and training batches per fit. A simplified circuit integrates towards the equilibrium of three positive conductances with a physical RC exponential. The ordinary GRU learns from the supplied interval. The scaled GRU also raises its retention gate to the duration in 20 ms units. We match parameter count and exposure. Runtime differs, and none of the three cells is the released 5M circuit. No timing solution from this study drives V2 or its devices.

## Held combinations

All arrays list fits 1, 2 and 3. Each fit gets 72 distinct withheld event histories and five clocks. The 360 observations below include repeated histories. The order score excludes 20 ties. For both deadlines to count, **each** must first cross zero within 20 ms. The arithmetic and motion columns require the correct rounded integer at the end of the visit. These integers enter as analogue levels. There is no printed arithmetic or physical reaching here.

| Practice | Cell | Both /360 | Order /340 | Sum /360 | Flashes /360 | Travel /360 |
|---|---|---|---|---|---|---|
| 20 ms | Circuit | 1, 2, 1 | 175, 213, 217 | 17, 53, 70 | 75, 58, 73 | 91, 58, 120 |
| 20 ms | GRU | 15, 14, 11 | 326, 304, 326 | 9, 79, 177 | 105, 84, 21 | 70, 82, 36 |
| 20 ms | Scaled GRU | 9, 11, 16 | 320, 296, 317 | 27, 67, 161 | 81, 62, 51 | 64, 91, 73 |
| 10–30 ms | Circuit | 3, 7, 5 | 219, 207, 207 | 20, 119, 118 | 129, 64, 56 | 113, 148, 130 |
| 10–30 ms | GRU | 8, 14, 18 | 326, 329, 326 | 30, 171, 218 | 120, 100, 117 | 130, 142, 111 |
| 10–30 ms | Scaled GRU | 18, 6, 10 | 326, 322, 328 | 2, 89, 186 | 95, 123, 75 | 132, 101, 128 |

My prediction that the circuit would beat the ordinary GRU under changed timing was wrong for the concurrent deadline test. A circuit may have a precise passive decay and still fail to interpret events or start the right timer. The circuit also had higher training loss. Equal example counts do not establish equal convergence.

Practice presents A first. Reverse starts, fixing elapsed integration to 20 ms, untrained weights, new digit combinations and longer visits are reported separately in the [panels](metrics/beat_panels.csv). In constant-rate practice, the centred explicit time input is always zero. Its coefficients do not learn from that course. A change of clock later excites this untrained channel. The mixed course keeps the same tasks at changing intervals.

[Training, timing and hashes](metrics/beat_fits.csv) · [Main totals](metrics/beat_totals.csv) · [Predeclared thresholds](LEDGER.md)

## Is an event stronger on a longer frame?

The [single revision](pulse_beat.py) applies a unit-time difference for the transient event. It uses measured time for the ongoing state. This explicitly supplies the distinction between background and event inputs. For initial state h, background u, event e and elapsed interval d the new response is the bounded sum

`F(h,u,d) + F(h,u+e,1) − F(h,u,1)`

Each arm evaluates the extra terms with shared parameters. This is more work per frame. The ordinary GRU retains its exact response. Fixed-rate practice is identical by construction, so its comparison reuses the saved 600-step weights and changes only the evaluation. The [replay](pulse_test.py) verified exact equality on the 12 unaffected controls per physical cell and all 20 per ordinary GRU. For mixed practice start each revised cell from the original initial arrays and refit. [Matched comparisons](metrics/pulse_pairs.csv) and [10 ms hard cases](metrics/pulse_10ms.csv) include both successes and regressions.

## What changed

On the 72 visits at 10 ms per fit the circuit's exact signed travel rose from 15, 17, 11 to 38, 31, 30. Counting flashes changed from 7, 12, 10 to 1, 16, 11. That is a gain of 25.93 points for travel and a loss of 0.46 points for counting. I expected at least five points on **both**. The scaled GRU gained 5.56 points for travel and 28.70 points for counting in aggregate, including one decline in travel. The ordinary GRU stayed exactly the same.

| Revised mixed training | Both /360 | Order /340 | Sum /360 | Flashes /360 | Travel /360 |
|---|---|---|---|---|---|
| Circuit | 5, 4, 1 | 220, 212, 215 | 1, 117, 124 | 164, 68, 58 | 168, 87, 234 |
| GRU | 8, 14, 18 | 326, 329, 326 | 30, 171, 218 | 120, 100, 117 | 130, 142, 111 |
| Scaled GRU | 12, 7, 15 | 325, 328, 331 | 13, 155, 239 | 160, 167, 110 | 147, 116, 111 |

Every fit still failed the concurrent timing gate. Separating duration from transient strength helped with some integration tasks. It did not reproduce the old single-pause performance when two deadlines had to remain active together. These small matched cells cannot settle how well the larger V2 model can keep an intention through dialogue or a drawing.

## Repeat locally

Use the environment from [the command list](COMMANDS.md) and unused output names. Each ordinary fit saves at 300 and 600 and replays 301–310. An independent process also replayed 301–600 for mixed circuit fit 1, including the optimizer and saved state, with zero discrepancy. The commands are for local CPU training. No paid work.

```powershell
foreach ($i in 1,2,3) {
    foreach ($cell in 'rc','gru','scaled') {
        & $py -I -B -u fit_beat.py --arm $cell --seed $i --name "v2beatbase$cell$i"
        & $py -I -B -u fit_beat.py --arm $cell --seed $i --mixed --name "v2beatvary$cell$i"
        & $py -I -B -u fit_beat.py --arm $cell --seed $i --mixed --impulse --name "v2beatpulse$cell$i"
    }
}
& $py -I -B -u fit_beat.py --restore v2beatvaryrc1/u000300.pt --name v2beatvaryrc1repeat
& $py -I -B -u pulse_test.py --name v2unitpulse
& $py -I -B beat_scores.py
& $py -I -B pulse_scores.py
```
