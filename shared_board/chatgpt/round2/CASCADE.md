## CA1. The owner's fixed pulse

An event lasts one tick and has unit Euclidean norm. A colour and
invented identifier arrive together. Each of three statements does
this once. Later a pulse requests one identifier. In the late-clue
test two keys share 12 bits. The first half of the question fits
both. The second half, in a separate pulse, determines which answer
is right. [Protocol](pass_marks_CA1.txt) · [Examples](cascade_data.py)
· [Circuit](cascade_model.py) · [Interventions](cascade_test.py).

### What happens to the pulse

Each node retains a differential voltage v between -1 and 1. Each
directed link has positive total conductance g and a signed balance
w between -1 and 1. Every receiver divides a fixed total load between
the input and its incoming links. The two rails of a link conduct
g(1+b)/2 and g(1-b)/2. These add to g for any permitted b.

```text
b_ij = w_ij + (1 - |w_ij|) m_ij
a_j = tanh(gain_j v_j)
target_i = sensor_i + sum_j g_ij b_ij a_j
v'_i = keep_i v_i + (1 - keep_i) target_i
u_i = tanh(4 (target_i - v_i))
e_ij = 0.42 u_i u_j
m'_ij = 0.995 (1 - |e_ij|) m_ij + e_ij
```

sensor is the projected pulse after tanh, multiplied by the fraction
of load reserved for input. keep is the exact exponential decay for
one step with frozen sources and total conductance one. All receivers
see the previous voltages simultaneously. The new balancing term acts
on the next tick. Repeated agreement can strengthen the noninverting
rail. Opposing transients can strengthen the other rail. Both
|b| and |m'| are at most one. This bounds individual voltages. It
says nothing by itself about how sensitive the whole circuit is.

A useful simplified case explains the link with attention. If traces
were a sum of past outer products u u^T, multiplying the trace by a
new pattern a would produce a sum of old patterns, each weighted by
its dot product with a. Here decay depends on the pair and the signals
evolve recurrently. The equality for the simple case does not apply
to the full circuit. There is no list of earlier words, normalized
attention table, separate addressing network or external memory.

The [fast weights paper](https://papers.nips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html)
describes such links to attention. [Differentiable plasticity](https://proceedings.mlr.press/v80/miconi18a.html)
also explores training recurrent models with changing connections.
[Experiments on nanowires](https://pubmed.ncbi.nlm.nih.gov/37083527/)
study physical working memory. CA1 is a numerical experiment with
active electronics and a deliberately chosen update rule. It gives
no measurement of a physical memristor or of energy consumption.

### Checks and limitations

All new training was from the desired final colour alone. The supplied
channel layout, encoding, fixed pulse schedule, read time and local
plasticity rule are human choices. New cases use disjoint parity of
24-bit identifiers. Both answers in a pair must be right. The hard
test of the mechanism moves ONLY the link histories between two
examples with the same final fact and question. On S, clearing all
state must make a pair impossible. On L the histories before the
question are identical, so crossing them must leave all answers alone.

On each tick from the final pulse to readout remove the eight largest
absolute recurrent contributions per receiver or eight uniformly
sampled contributions. The remaining state evolves online. In the GRU
apply the analogous test to six of 58 candidate inputs with the
original reset and update gates. This comparison is approximate.
For the sensitivity probe change coordinate zero by 0.0001 toward the
opposite sign. Report median, 95th percentile and mean across visits
in each JSON file. A ratio greater than one means amplification relative
to that original change. The measurement includes a finite noise floor.

```sh
python -I -B cascade_check.py
python -I -B cascade_fit.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B cascade_test.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B cascade_report.py --export
python -I -B audit.py CA1
```

Use a private CIRCUIT_WORK folder as above. The public audit needs
only the scripts and published results. Training takes nine runs and
may be split between processes. Model C has many more temporary
scalars than its two competitors, even though learned parameters
are closely matched. This is a real cost.

## CAB. Does the first half really contribute?

There is a shortcut in L. With a different ending for each key, the
ending alone may be enough. The [second check](pass_marks_CAB.txt)
makes that impossible for a complete group. Give three keys built
from A or B followed by U or V. The three questions are AU, AV, BU.
If only the ending survives, AU and BU will get the same answer.
If only the beginning survives, AU and AV will. All three colours
are different. There is no feedback between these questions.

Exchange whole states between AU and BU just before U arrives. Since
every subsequent input is the same, the predictions must be exchanged.
Then repeat with only node voltages exchanged and with only the link
histories exchanged. The same physical units can serve different
functions at different times, so it is worth asking separately where
the circuit stores the facts and where it stores part of the question.

```sh
python -I -B pulse_pair.py check
python -I -B pulse_pair.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B pulse_pair_report.py --export
python -I -B audit.py CAB
```

Export CA1 first. Each CAB result has to match a recorded endpoint.
The panels need no extra training. The final accuracy per group counts
only all three correct. Single-answer figures also include the two
questions that can sometimes be answered from one half alone.
