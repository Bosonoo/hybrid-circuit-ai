# One numerical checkpoint for an interrupted desk visit

[Goal](V2_5.md) · [Operating conditions](SAMEWINDOW.md) · [Training a destination](GATEHOUSE.md) · [Answer check](CLAUSEWAY.md)

A real advance in engineering is the ability to **load one file, step one state and observe the same successes and mistakes**. The small electrical writer, the large electrical writer and the small GRU comparison are three *separate* candidates. None consults either of the others. Each file contains the actor's numerical arrays, including its sensory tables, tokenizer and controls. The starting weights came from earlier stages of training. The runtime still uses the marked simulator, a calibrated glyph contact, key matching, text processing, phase logic, withdrawal, hand and learned subcircuits. This first assembly does not establish joint end-to-end training, ordinary desktop vision or a general companion.

## Rebuilding

The [builder](lifecase_run.py) first reconstructs the earlier desk, hashes it and the actor, checks every array by shape, dtype and bytes and tests rejection of a false digest. The [loader](lifecase_cell.py) uses fixed constructors and bounded numeric storage. We store the font used by the examiner separately. The public code contains no checkpoints. Set `H` to the private numerical data directory. Each command below runs in a separate process from this project. Run the relevant SAMEWINDOW and AIRLOCK scripts first. Use the pre-existing CPU environment and the same deterministic settings recorded in the pack.

```sh
A=barebriefbase
I=1
python -I -B -u lifecase_run.py "$H" "$A" "$I" samewindow build
for M in samewindow airlock
do
  for P in fresh4 replay4 compare4 fresh16 replay16 compare16
  do
    python -I -B -u lifecase_run.py "$H" "$A" "$I" "$M" "$P" || exit 1
  done
done
```

For the larger circuit set `A=onceballadlarge`. Set `I` to 1, 2 or 3 as available. For the `bareequalres` comparator use `python -I -B -u lifecase_control.py "$H" pack "$I" "$M" "$P"`. The very first comparator build hit an overly narrow constructor check. It required six motor tensors. The GRU has eight. Keep that check in the two original electrical runs and require the exact alternate names in [the comparator](lifecase_gru.py) under its own [entry point](lifecase_control.py). No pressure, action, training or scoring rule changed.

On recovery a Python file hook rejects a read of another experiment under the data root. It is a regression check, not a security boundary. Simulation starts on fresh pixels. The comparison against the old visit happens afterwards. The packed actor and earlier model must agree on the whole scored trace, including mistakes. Where the specified contact or echo occurred, save the live tensors, randomness and world in the middle and test the remaining events again. Other visits may terminate before the requested interruption. They are recorded as such. Absence of contact is no evidence about restoring a press.

## First packages

| Writer family, seed 1 | Arrays | Floating values | File bytes | SAMEWINDOW matches / 16 |
|---|---:|---:|---:|---:|
| Small circuit | 101 | 5,431,158 | 22,254,526 | 16 |
| Large circuit | 146 | 52,681,110 | 211,267,356 | 16 |
| GRU comparison | 105 | 5,412,829 | 22,182,746 | 16 |

Each of these three actors also matched all 16 AIRLOCK histories when loaded into a new process. The large repeat stopped once at a disk-space admission check before the 16-case pass. After capacity returned it resumed under the same rules. The replay checks cover both the four-case screen and all 16 visits. The 16-case result includes the four-case screen.

These counts include buffers. Each group of 16 comprises four request sequences crossed with two marked faces and two response delays. They reuse the same simulated worlds. The integrated task bar is unchanged. Agreement with an unsuccessful baseline is still a behavioural failure.

Full fingerprints, stage coverage, per-visit comparisons and later progress are in the `metrics/lifecase_*` tables. Recount with `python -I -B test_gatehouse_public.py --public`. See [measurement code](gatehouse_scores.py). Keep the numeric actor and mid-visit snapshots private and local. No operating-system input, restore of physical held keys, publication of weights or GPU rental by this experiment.
