# CF1-R1 · Learned gates for single-word fields

This is the one conditional revision of [CF1](../cg_native_facts/README.md).
Each fresh model receives the same kind of extra cells. The circuit version
uses no GRU at inference. H is evaluated in a separate process as a control.

## How the gate works

At each heard character, the original model advances. A new linear readout
looks at the circuit's third layer and 24 banks of short, decaying input
traces. In H it reads the corresponding GRU hidden state. This readout can
open one of eight writes, select a queried field, request the spelling current,
or do nothing. The normal Q and A framing indicates whose turn it is.

Each field holds up to 16 letters and a stop pulse. A letter enters as 32
bounded voltages. The next write to a field resets that field alone. The first
non-letter shuts the switch. In a reply the original model receives an initial
bias learned from the first five characters of known and unknown replies, and
a spelling current when it reaches a value. All of these tensors belong to the
same live state. There is no text lookup, second generator, or access to the
expected answer at test time.

This is deliberately narrow. Field count, word boundaries, recognition of
the speaker and the letter code are supplied by design. Training has explicit
labels for reading and writing. The added cells cannot hold arbitrary sentences,
multi-word addresses or an unlimited collection of personal facts. Their
state cost is separate from the learned parameter count.

## Reproduce

Use the environment and external fresh snapshots from CF1. The conditional
run checks for the three native results first. Use a clean output folder, as
existing R1 scores are protected from replacement.

```sh
python -I -B -u cg_hold_revision.py check --graph --gpu-mem-gb 4.8
for arm in M H; do
  for seed in 1 2 3; do
    python -I -B -u cg_hold_revision.py run --arm "$arm" --seed "$seed" --graph --gpu-mem-gb 4.8
  done
done
python -I -B cg_hold_revision.py digest
```

The additional whole-sentence test scores both the first familiar wording
and D4's unseen sixth wording. The latter helps distinguish locating a word
in a familiar question from understanding a differently phrased question.
The follow-on [continuous session](../cg_stream_check/README.md) tests several
fields in the same state.
