# One pulse per message

[PW1 questions](pass_marks_PW1.txt) · [Model](pulse_world.py) ·
[Four controls and readout](pulse_world_exam.py) · [Smallest cascade](CASCADE.md).

A word encoder and a pen-and-text output population switch on for each
message. Neither has a state between messages. The only continuous
state in C is the same 80 cell charges and 6,400 local histories as
CA1. All messages use the same learned step. Every fit starts from
scratch with one optimizer over all its learned parameters.

### One transition

The same small typed world, complete messages, empty lines, alphabet,
padding conventions, word encoder, answer population and clock as
[DW1](MIXED_WORLD.md). Use the absolute pen outputs. The projection of
the current message x is a 27-wire pulse, normalized to unit length
(with floor 1e-7). Each branch processes this signal once and zeros
three times. The clock is supplied. No learned choice of when to stop.
The reply drive combines x and the resulting voltages. It is held
steady while emitting at most 25 words, spaces, marks or steps. The
answer does not reach the next turn. There is no extra memory update
during this emission. No state other than the values in the last
column survives. The model cannot look back through the text.

| Design | Inside the four ticks | Total trained | Between messages |
|---|---|---:|---:|
| C | Original circuit with local histories | 709,278 | 6,480 |
| F | Same circuit with fixed links | 709,278 | 80 |
| G | Ordinary GRU | 704,985 | 58 |
| P | GRU with local histories | 710,800 | 6,480 |

C and F share the same initial weights, use the same charge units for
the rest of the model and differ only in the use of local histories.
G and P use GRUs throughout. In P the hidden-to-candidate drive also
receives the current through the changeable links as in [CW1](word_voltage.py).
It uses a low-rank projection to match parameter counts. G has full
matrices. The G versus P difference includes those structural changes.
No architecture gets role labels or a subject list.

### Fitting and checks

Use the three streams of [DW1](MIXED_WORLD.md) byte for byte. 18,000
updates, final only. The maximum learning rate is 0.00185. Use three
times this on all four pulse cores, with the same warmup and decay.
The shared components and the total training loss keep DW1's settings.
There is no intermediate loss. The only answers are the whole lines
and movement demonstrations. C, F, G and P all have to match replay
of their standalone cores on the pulses. Check all four derivatives,
stream equivalence and current-message controls before training.

```sh
python -I -B pulse_world.py check --device cpu
python -I -B pulse_world.py check --device cuda
python -I -B pulse_world.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
```

The three extra probes read one tick, hold the normalized signal
for four ticks or hold one quarter of the normalized signal for
four. They always carry the ordinary four-tick state forward, and
its final fingerprint must match in the probe runs. Full and weak
holds operate at the input to the pulse core, before its learned
saturation. A human supplies these probes. Neither the tag nor
an answer enters the model.

### Recount the answers

```sh
python -I -B pulse_world_exam.py evening C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B pulse_world_exam.py morning C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B pulse_world_exam.py exam C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B pulse_world_report.py --export
python -I -B audit.py PW1
```

The last command needs only the public evidence. In addition to the
DW1 rules it checks the starting point of paired C and F fits, the
same practice as DW1, the final state for every probe, and the exact
responses when removing a state that is already absent.
