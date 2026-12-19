# Which request arrives first?

A small bank of electrical charges can track two delays across changing time steps. It can also fire early when no request exists. The second test here counts each emitted pulse from before any request until the end of the trial.

[HEADROOM](OFFGRID.md) fixed the problem of counts running out of room by reducing charge per event. Presenting request B first still reduced the number of pairs within tolerance to 274, 285 and 276 of 512. If request A was nearly always first during practice, the timing output may have used that shortcut.

## Change the practice order

In [TEMPO](tempo_world.py), 16 of every 32 practice histories exchange the two cue positions, with the same requested durations, noise, flashes and displacements. Each fit sees 600 batches of 121 ticks, 19,200 histories. No absolute time, cumulative event counts or target crossings enter the model. Practice supplies requested delay values on cue pulses, measured frame duration each tick, crossing targets and the original arithmetic, count and displacement labels. [Fitting](fit_tempo.py) keeps the CHIME crossing objective and the quarter-size charges from HEADROOM. No change to the older controls.

- Each fixed electrical bank has 24 live values. There are eight mixed input currents at three decay rates. A nominal control ignores the reported interval in its discharge. The fixed diagonal GRU uses the same mixing and taus, with complementary injection or an injection compensated to retain a fixed pulse amplitude as time changes. All use the same 150 fitted readout parameters.
- The [trained controls](tempo_control.py) have 2,526 coefficients each. The recurrent circuit, GRU and interval-aware GRU get the same 600 Adam updates at 0.003 with norm clipped at 1. Their original outputs and a refit of their 150 output coefficients on the frozen recurrent states are separate controls. The fixed banks are cheaper and far more structured. See [times, fits and exact replay](metrics/tempo_training.csv). Training was on CPU. No learned control beat the fixed banks with this amount of practice.
- A [separate recount](tempo_scores.py) checks 1,380 panels. The new development deck has 128 distinct duration pairs drawn at millisecond offsets away from the practice grid. Each is tested at four clocks and either start order. The two requests start after a variable wait and remain embedded in a five-second event history. Counts of 1,024 are these matched variants. They are not 1,024 independent lessons.

| Trials with both contacts within 20 ms | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Older five-second A first, of 512 | 504 | 504 | 504 |
| Older five-second B first, of 512 | 510 | 509 | 510 |
| New five-second electrical bank, of 1,024 | 1,009 | 1,009 | 1,009 |
| New compensated diagonal GRU | 1,009 | 1,010 | 1,010 |
| New nominal electrical bank | 329 | 331 | 330 |
| New interval-scaled diagonal GRU | 240 | 248 | 242 |
| New refit learned circuit | 1 | 3 | 3 |
| New refit learned GRU | 1 | 1 | 2 |
| New refit learned interval-aware GRU | 3 | 0 | 4 |

The prediction of better reverse order was right. The electrical bank retained all the counts and signed distances in the older long comparison. Two contacts exactly on the millisecond deadline were rare. At most two of the new 1,024 pairs per fit did so, in part because the deadlines fall between observed samples. Even choosing the nearest sample is much harder than the 20 ms test. See [all training conditions](metrics/tempo_summary.csv), [individual panels](metrics/tempo_panels.csv) and [misses](metrics/tempo_misses.csv). On the earlier CHIME and OFFGRID sets the full marks, including arithmetic on CHIME, gave 14, 14, 15 of 15 and 12, 12, 12 of 15 respectively. All three failed the 10 to 50 ms interval pattern on OFFGRID. For example, fit 1 got only 83 of 128 ordinary pairs. No clock has been removed.

## Count what the circuit actually proposes

The old score ignored outputs until a cue arrived. **Every new electrical pair had an early nonpositive voltage.** In TEMPO R [the new connection](tempo_ready.py) estimates two presence levels on the same 24 values. Each label teaches whether that request has arrived yet, including time after its deadline. There are 50 extra fitted coefficients and two previous high levels in state. The contacts are active at presence ≥0.5 and deadline voltage ≤0. A rise drives a pulse. [The training and replay](fit_ready.py) hold all other predictions equal, compare presence with a constant high input, and cut at tick 64. No test labels suppress pulses. A repeat, an early pulse or an unrequested pulse fails the safety condition on that panel. Thresholds are in the [ledger](LEDGER.md), logged before fitting.

| TEMPO R, all attempts counted | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Both timed and emitted once / 1,024 | 1,009 | 1,009 | 1,009 |
| Correct strict order / 1,024 | 1,018 | 1,014 | 1,015 |
| Only A present, correct / 1,024 | 1,015 | 1,015 | 1,015 |
| Only B present, correct / 1,024 | 1,016 | 1,014 | 1,014 |
| Neither present, silent / 1,024 | 1,024 | 1,024 | 1,024 |
| Early, double or unrequested pulses across these variants | 0 | 0 | 0 |
| Compensated diagonal GRU, both timed / 1,024 | 1,009 | 1,010 | 1,010 |

The forecast of failures on missing cues was too pessimistic for the fixed charge bank. With presence fixed high the first fit fired 2,048 premature and 2,048 duplicate pulses on the full pairs. With learned presence every joint panel passed on this new deck. That still leaves mistakes in strict order and older irregular cases. The timing circuitry has dedicated calibrated inputs, rates and edges. The matched diagonal GRU essentially ties. No inference about an innate advantage over a GRU, V2 desktop performance or an ability to interpret a natural request for a duration follows.

[The pulse recount](ready_scores.py) checks every event timestamp in 4,200 panels. See [totals](metrics/ready_summary.csv), [panel decisions](metrics/ready_panels.csv), [misses](metrics/ready_misses.csv) and [60 fresh-process checks](metrics/ready_replay.csv), each ten ticks across 128 histories. Every replay had zero discrepancy.

## Reproduce locally

Use the [environment variables](COMMANDS.md) and unused private output names. No weights, captures or private paths belong in this directory.

```powershell
foreach ($s in 1,2,3) {
    foreach ($m in "rc","gru","scaled") {
        & $py -I -B -u tempo_control.py --seed $s --arm $m --name "v2tempo$m$s"
    }
    & $py -I -B -u fit_tempo.py --seed $s --name "v2tempo$s"
    & $py -I -B -u fit_tempo.py --seed $s --previous "v2tempo$s" --name "v2tempoagain$s"
    & $py -I -B -u fit_ready.py --seed $s --name "v2ready$s"
    & $py -I -B -u fit_ready.py --seed $s --previous "v2ready$s" --name "v2readyagain$s"
}
& $py -I -B tempo_scores.py
& $py -I -B ready_scores.py
```
