# CA1. The owner's fixed pulse

An event lasts one tick and has unit Euclidean norm. A colour and
invented identifier arrive together. Each of three statements does
this once. Later a pulse requests one identifier. In the late-clue
test two keys share 12 bits. The first half of the question fits
both. The second half, in a separate pulse, determines which answer
is right. [Protocol](pass_marks_CA1.txt) · [Examples](cascade_data.py)
· [Circuit](cascade_model.py) · [Interventions](cascade_test.py).

### Should the biggest signal win?

**Let several paths meet.** Removing the single largest input to
each cell still allowed the circuit to get 2,118 groups completely
right. Keeping only the largest left 584. The signals can agree,
cancel or change one another's direction. No rule deliberately
selects a winning path in the ordinary model.

Here is a direct comparison on the **same** test each time. Imagine
three codes for three colours. Two codes start the same way and two
end the same way. The circuit gets the start of a question, waits
through twelve blank steps, then receives its end. All three codes
are queried separately from the same starting state. A whole group
requires three correct answers. All codes are outside practice.

| Change during or after the last clue | Changing wires | Fixed wires | GRU |
|---|---:|---:|---:|
| Read on the last clue | 422 | 57 | 79 |
| Read three ticks later, as practised | 2,255 | 140 | 319 |
| Read twelve ticks later | 1,049 | 32 | 57 |
| Read 96 ticks later | 96 | 18 | 10 |
| Repeat the full pulse four times | 570 | 36 | 181 |
| Repeat a quarter pulse four times | 2,235 | 89 | 151 |
| Keep the single strongest outside input per receiver | 584 | 83 | 37 |
| Remove just that strongest input | 2,118 | 82 | 161 |
| Keep the strongest tenth per receiver | 1,996 | 129 | 181 |
| Keep just one exit per sender | 329 | 82 | 50 |

Whole groups out of 2,304, adding three runs of 768. These are
counts for understanding the effect. All pass decisions still use
every seed separately. After the timing rows each intervention uses
the normal clock. All paths participate unless specified. Each
choice of connections is made again at each of the final four
steps, with sensor and self unchanged. On the GRU it only alters
the candidate update, leaving the gates alone.

Recount the second, exact-start CA1R replay in the
[timing results](results/CAT/second.txt) at T12, [pulse and outgoing
paths](results/CAV/second.txt) at gap 12 and [incoming
paths](results/CAS/second.txt) at gap 12. C and F have 80 nodes.
C also has 6,400 live numbers on the links. This GRU has 58 hidden
numbers and similar learned parameter count. The [message
test](PULSE_WORLD.md) includes a separate GRU with equal live state.
No external memory or intermediate teaching label is used here.

One important distinction is that the last clue carries information.
Its strength is fixed but its direction depends on the question.
[FP1](pass_marks_FP1.txt) separately asks whether exactly the same
pulse can release different answers **after** a complete question.
Changing the pulse duration in the table also changes what the
network saw relative to practice. It does not establish a universal
best voltage or duration.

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

### An exact connection to attention

There is also an identity for the **full** nonlinear model. Pick
one receiver i and label the tick just about to run t. Start from
a blank link memory. Write f for the fraction of old memory
retained on a particular wire. Expand the update once for every
earlier tick s. A product over no later ticks is one.

```text
f_ij(s) = 0.995 (1 - |e_ij(s)|)
F_ij(s,t) = product of f_ij(r) over s < r < t
D_ij = g_ij (1 - |w_ij|)

m_ij(t) = sum over s<t of 0.42 u_i(s) u_j(s) F_ij(s,t)

memory part of current into cell i now
  = sum_j D_ij m_ij(t) a_j(t)
  = sum over s<t of 0.42 u_i(s) [sum_j D_ij F_ij(s,t) u_j(s) a_j(t)]
```

The bracket measures how well the current sending pattern
matches the transients from an earlier tick. Each receiver has
its own comparison because the gain and retained fraction depend
on both ends of the wire. It can be negative. An earlier pattern
can reinforce, inhibit or cancel another one. This follows by
substituting the actual update, even though the earlier values
themselves depend on the history. It is exact for that trajectory.
It does not make an input at a given time independent of earlier
inputs. The sum describes one part of the current. The fixed
conductances, sensor, retained voltage and readout also matter.

There is no array of old inputs in the running network. It
keeps 80 voltages and 6,400 wire histories. Expanding the sum
afterwards takes extra space. The circuit uses just the current
matrix each tick. Unlike the additive special case in work on
[linear attention and fast weights](https://proceedings.mlr.press/v139/schlag21a.html),
there is no requirement for a single scalar attention weight
per past event. This identity alone would hold with useless
parameters. [The following cut](#cpd-which-writes-are-needed-when)
checks whether the learned answer actually depends on the match.

### What rejoining paths can do

Consider a single input pulse x in a simpler, linear version with
a fixed one-tick transition T. After two steps, node i receives

```text
(T² x)_i = sum_j sum_k T_ij T_jk x_k
```

Each product is the contribution of one two-hop path. The sum does
what a hard winner cannot. Three paths carrying +0.2 can outweigh
one carrying -0.5. Two large contributions of opposite sign can
cancel. A later pulse y adds another term. After one more step it
is T³x + Ty if y arrived at the preceding step. The older signal
does not have to leave before the next arrives.

The actual model adds saturation and a balance that changes on every
edge, so the second pulse can affect what becomes of the first. It
is possible for stored traces to outlive the visible activity. For
instance, if every transient is zero, the link retention after 100
ticks is 0.995^100, about 61%. With a current flowing there is a
different retention factor on each link. That arithmetic cannot
predict how well the model will remember an answer.

Two different changes take place. During a visit the local currents
alter temporary conductances. Across visits the final task loss trains
the projections, areas, balance, speed and gain by gradient descent.
A cascade has no built-in way to know it reinforced a bad guess.
There is no ongoing change to permanent weights at inference here.

### How this differs from the companion

The [word model](pulse.py) already has fast connections between a
learned address and the spelling or sense of a word. The later
[association rule](associations.py) writes a projection from one
pattern to another when a message comes in. Those mechanisms give
the circuit a specified place to write and read. The
[command feedback](modulation.py) lets an incoming instruction
change the effect of the preceding state. CA1 instead places memory
on all the recurrent connections. Every tick can change it, even
while the circuit is forming the answer. That makes memory easier
to disturb. It is also why the swapping controls matter.

For a repeatable view of one trajectory, run
`python -I -B cascade_replay.py` after the CAB measurements below.
It takes the first held-out group from circuit seed one, with one
blank tick between the two halves. The private output contains all
80 node voltages and the largest 32 signed recurrent contributions
for each tick. The replay checks the final three answers against the
test file. Its intermediate outputs have no training targets.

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

## CAH. Are the paths just self feedback?

[Compare](pass_marks_CAH.txt) two kinds of change. Exchange just
the temporary connections between distinct nodes, or just those
that return to their own node. This moves the stored state. Then
try dropping a single current into each node on every tick of the
answer. Remove its own feedback, its largest other input or one
random other input. This changes the way it answers. The tests can
disagree if the strongest connections and the most useful memories
are in different places. The GRU's cut affects the candidate alone.

```sh
python -I -B cascade_paths.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B cascade_paths_report.py --export
python -I -B audit.py CAH
```

The CA1 and CAB reports must already exist. Every unmodified
answer, question and endpoint must match. A measured contribution
belongs to a particular time, even if the same connection carries
a very different current at the next step.

## CA1R. Can it learn to hold an unfinished thought?

[The single revision](pass_marks_CA1R.txt) changes practice only.
In the first study two objects could share the beginning of their
names. We asked about one of those two, with almost no chance of
the ending having two matches. There was little reason to carry
the first part. In the new lesson there are matches at both ends.
An independent change gives it longer gaps to practise. This yields
four sets of checkpoints. O replicates the original training
examples on the same devices as the other three. R is the model
designated in advance to repeat all CA1, CAB and CAH tests.
Q and D isolate the changes in the data. The original models
remain unchanged.

```sh
python -I -B linger_check.py
python -I -B linger_test.py check
for version in CA1O CA1D CA1Q CA1R
do
  python -I -B linger_fit.py "$version" C1 F1 G1 C2 F2 G2 C3 F3 G3 --device cuda
  python -I -B linger_test.py "$version"
done
python -I -B linger_again.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B linger_prior.py --export
python -I -B pulse_pair_report.py --source CA1R --export
python -I -B cascade_paths_report.py --source CA1R --export
python -I -B linger_report.py --export
python -I -B audit.py CA1R CAB CAH CAD
```

The public repeat checks that version O used the very same lessons as
CA1, that all four versions started from identical weights per seed
and model family, and that the S answers in the two R reports agree.
Private weights live in the same location as CA1. [Extra questions](linger_test.py)
exclude identifiers from the original tests as well as practice.
There are 768 new sets per seed, with three related objects and a
reserved fourth object. The four-object condition repeats a colour
on one diagonal. A response based on a single half alone cannot be
right on the whole group. An additional unrelated identifier is
reserved for the interruption. Only the original case and its new
training counterpart appear in the illustration.

## CAR. Keep only the loudest signals

[Protocol](pass_marks_CAR.txt) · [Experiment](rejoin.py). During
the answer, preserve self currents and either the biggest other
input to each node, the biggest tenth, or a random tenth. In the
matched condition, scale the survivors to the total absolute size
of all nonself inputs. A strong positive and a strong negative input
that used to cancel can now make a strong net signal. There is no
reason magnitude matching alone should recover the original answer.
Repeat without any cuts, holding temporary links unchanged through
the question. Check exactly which individual answers match the two
earlier records.

```sh
for version in CA1 CA1R
do
  python -I -B rejoin.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source "$version"
  python -I -B rejoin_report.py --source "$version" --export
done
python -I -B audit.py CAR
```

Mathematically each temporary change is symmetric under exchange
of source and destination. The trained areas and signed gains need
not be. Floating-point multiplication evaluates the 0.42 factor
with the first node before multiplying by the second, so exact
bitwise symmetry is a stronger demand than the equation alone.

## CAM. What determines which inputs matter?

[Protocol](pass_marks_CAM.txt). For each case freeze a record of which
currents were strongest in CAR on each tick. In a fresh replay the
model always uses its own values. Change only which links get through.
Try another story, a different question in the same story, its own
schedule in reverse order, or a single fixed list taken from the
frequencies among all other groups. The examiner has to see the other
trials to make this last comparison. No such procedure runs in CA1.

```sh
for version in CA1 CA1R
do
  python -I -B pulse_routes.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source "$version"
  python -I -B pulse_routes_report.py --source "$version" --export
done
python -I -B audit.py CAM
```

The public files record decisions, selection overlap and a
fingerprint of the schedule. Regenerating the actual currents or
the schedules requires the private models.

## CAJ. Limit how far a pulse can travel

[Protocol](pass_marks_CAJ.txt) · [Calculation](pulse_depth.py).
Take the first pulse of the question. Run a copy without it, and
separately one with a different, legitimate question. Let the actual
model hear the real question, but make it hear from its neighbours
as if they were answering the other one. That is the zero limit.
To allow one crossing, give it neighbours from the zero limit.
For two, take them from one. Repeat until the effect of the pulse
could have gone as far as it would in an unrestricted response.

The incoming trace belongs to its receiver. Its local end changes
with the receiver. Its far end uses the neighbour's transient from
the same comparison that supplied the neighbour's voltage. The
neighbour sends its old voltage before the update. Its transient
can change the trace, which only affects voltage on the next tick.
The readout sees all neurons as usual. Every diagonal source sees
the unmodified local value. A GRU gets this restriction on reset,
carry and candidate. Unlike earlier cuts this includes the gates.
It is important to allow both kinds of cross-cell signal in C.

```sh
python -I -B pulse_depth.py check
for version in CA1 CA1R
do
  python -I -B pulse_depth.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source "$version"
  python -I -B pulse_depth_report.py --source "$version" --export
done
python -I -B audit.py CAJ
```

These restrictions examine the effect of one pulse. They use
extra calculations and can disrupt coordination among cells.
A group with results that differ between limits is evidence that
the transmission matters. This does not measure the exact route,
the physical propagation speed, or a minimum number of neurons.

## CADx. Reusing the exact starting values

The first environment used a different tensor library and processor
from the second. The same seed gave slightly different bits.
[Initial differences](results/CADx/initial.txt) and
[decision before scoring](pass_marks_CADx.txt). All four practices
within each environment start from the same state per model and
seed. C and F have identical starts. Both sets of runs remain private.

Use [pulse_starts.py](pulse_starts.py) to write untrained CA1 and CW1
arrays once in each environment. Copy the first CA1 values and hashes
into a fresh private work folder. Substitute this training command.

```sh
python -I -B seeded_fit.py check
for version in CA1O CA1D CA1Q CA1R
do
  python -I -B seeded_fit.py "$version" --device cuda
done
```

Use the original CA1 environment for scoring those files. For the
additional first attempts (CADx) and independent word test (CW1),
set PULSE_INITIAL to the full path of the respective CA1_init.npz or
CW1_init.npz made in the second environment. Scoring reconstructs
the initial model and checks its exact digest before loading trained
weights. The public records contain no parameters.

## CAV. Holding the pulse or letting it travel

[The voltage test](pass_marks_CAV.txt) keeps the same four steps.
We can change the last clue from a single pulse followed by three
silent steps to a sustained voltage. Three levels test different
ideas of "same strength". With the original amplitude, the
four inputs have four times the total and four times the sum of
squares. At half amplitude they have the original sum of squares.
At quarter amplitude they have the original sum. These refer to
the input signals. They do not measure energy in a circuit.

At each step we can also keep the largest incoming signals or
the largest signals leaving each cell. A cell receiving many small
votes may hear none of them if another cell is a better destination
for all those signals. The comparison holds the number of external
connections fixed across both choices, with the self links present.
Ranking requires all the currents. We cannot infer faster hardware
from fewer contributions to the final sum.

```sh
python -I -B pulse_exit.py check
for version in CA1 CA1R
do
  python -I -B pulse_exit.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source "$version"
  python -I -B pulse_exit_report.py --source "$version" --export
done
python -I -B audit.py CAV
```

The report requires the CAT predictions below. A node can receive a
larger current from one input yet settle in the other direction.
The reversal statistic asks how often that happens in the external
sum alone, including all cells on all four steps. Cancellation is
one minus the sum of absolute receiver totals divided by the sum
of all absolute contributions. Neither is a measure of accuracy.

## CAT. Waiting through a response

In [the timing study](pass_marks_CAT.txt) we let the ordinary
process run uninterrupted. Count the same group before and after
the usual three-tick reading. A gain can hide a loss when some
previously wrong groups come right and others go wrong.

```sh
python -I -B pulse_time.py check
for version in CA1 CA1R
do
  python -I -B pulse_time.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source "$version"
  python -I -B pulse_time_report.py --source "$version" --export
done
python -I -B audit.py CAT
```

P counts only AU and BU, which share an ending. T adds AV. The checks
at three require exact prediction agreement with all the earlier tests.
There is no use of reply content or timing to control the next step.

## CAS. Which signal determines the direction?

[CAV](pass_marks_CAV.txt) measured the share of receiver signals
which point the opposite way from the strongest individual input.
[CAS](pass_marks_CAS.txt) uses the same held cases. Consider a node
with incoming contributions +5, −3, −3 and −3 in arbitrary units.
Its sum would be −4. Keeping only the strongest gives +5. The sign
test gives +4. The size test gives −5. Muting a disagreement gives
zero and removing only the strongest gives −9. Real voltages are
bounded and scaled. These are changes to the external part of a sum
before the receiver's own signal and sensor contribute.

The comparison is repeated at each of the final four ticks. The
examiner can see the full collection of currents. The unperturbed
circuit still uses all the paths. A cut tests a dependency of this
learned solution. No hardware speed or anatomical path is inferred.

```sh
python -I -B pulse_sign.py check
python -I -B pulse_sign.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source CA1
python -I -B pulse_sign_report.py --export --source CA1
# Use the exact-start work directory for the next two calls.
python -I -B pulse_sign.py C1 F1 G1 C2 F2 G2 C3 F3 G3 --source CA1R
python -I -B pulse_sign_report.py --export --source CA1R
python -I -B audit.py CAS
```

## CP1. Can two pulses describe a chain?

[Commitment](pass_marks_CP1.txt) · [Training](chain_pulse_fit.py)
· [Exam](chain_pulse_test.py) · [Scoring](chain_pulse_report.py).

Two groups of 12 wires carry identifiers and three more carry a
colour. A single event might say A means B. A later event might say
B is green. The question lights A for a single tick. Can green
still be read five ticks later? The test switches the first link,
the final colour assignment and the question independently.
A whole group needs eight correct answers. The three-link panels
use a depth never taught. No answer is fed back into any input.

C and fixed F reuse CA1's untrained starts as does G. P uses the
CW1 factorized GRU with a new three-way readout. In C F G P order,
15,443 / 15,443 / 15,315 / 15,564 trainable numbers, with live
state 6,480 / 80 / 58 / 6,480. Score the last update, 18,000.
Start with 1,800 direct problems alternating two and three branches.
Next 2,700 with two branches and two links, alternating layer order.
Then 1,125 cycles of 12. Each has one direct set per width, six
two-link sets at width two and four at width three. Use both orders
equally for each indirect task. A set has 96 stories with independent
colours. Use CA1's AdamW schedule, peak 0.006, warmup 240 updates.
Each run learns only the requested final colour. Input coding,
practice mix, topology, update, timing and choice of output are
designed. No external changing state or labels for the middle.

Use a private CIRCUIT_WORK directory. The two checks can also run on
CUDA. The reference step needs no fitted weights. Give all four
models of a seed the same start file and practice generator.

```sh
python -I -B chain_pulse_fit.py roots
python -I -B chain_pulse_fit.py check --device cpu
python -I -B chain_pulse_test.py check --device cpu
python -I -B chain_pulse_report.py --check
python -I -B chain_pulse_report.py --reference
python -I -B chain_pulse_fit.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B chain_pulse_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B chain_pulse_report.py --export
python -I -B audit.py CP1
```

## FP1. A fixed pulse after the question has ended

[Protocol](pass_marks_FP1.txt) · [Practice](fixed_signal_fit.py)
· [Exam](fixed_signal_test.py) · [Scores](fixed_signal_report.py).

A separate unit pulse requests the pending colour. Every trial gets
the same request or a blank. It is −1/√3 on all three colour lines,
zero elsewhere, independent of the facts or question. A random 24 of
96 cases per update get the blank and must return the silent class.
Only that final four-way answer is supervised. A person chooses the
wire code, release convention, silence instruction, timings, response
deadline and update. No external storage or task label. The pulse
is supplied from outside. Learning to release an answer on request
is distinct from deciding when one wants to speak.

Use CW1's 4-way starts with CA1R's keyed stream, 12,000 updates.
Same CA1 AdamW and schedule stretched over all 12,000. Hold the
question pending for 0–2 quiet ticks in the first 2,400 updates,
then 0–8. Read once after three further quiet ticks. Give every
model exactly the same practice per seed. In C F G P order,
15,524 / 15,524 / 15,374 / 15,645 trainable numbers, with live
state 6,480 / 80 / 58 / 6,480. Save only final weights privately.

A complete group needs all three requests under both colour
assignments, with and without the release signal. Each additional
test at four and sixteen ticks uses the same six pre-signal states.
Swapping just one kind of stored value tests the dependence of these
particular solutions on it. A discharge is a hypothetical intervention.
The models are never taught to recover from one. All timing, control
and held samples are fixed before practice. Use a private CIRCUIT_WORK.

```sh
python -I -B fixed_signal_fit.py roots
python -I -B fixed_signal_fit.py check --device cpu
python -I -B fixed_signal_test.py check --device cpu
python -I -B fixed_signal_report.py --check
python -I -B fixed_signal_report.py --reference
python -I -B fixed_signal_fit.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B fixed_signal_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B fixed_signal_report.py --export
python -I -B audit.py FP1
```

## CPT. Does the answer time depend on the number of links?

Use the [CP1 weights](pass_marks_CP1.txt) without a single further
update. The original look at three links suggested three more ticks
per link. We [wrote down a fresh test](pass_marks_CPT.txt) before
building it. An intervention on every intermediate assignment must
flip the answer if it is downstream of the question, and leave the
answer alone otherwise. Exam B starts each set of four queries from
the same saved in-memory state. It separates the length of a history
from the number of links still to follow.

```sh
python -I -B chain_time_test.py check
python -I -B chain_time_test.py check --device cuda
python -I -B chain_time_report.py --check
python -I -B chain_time_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B chain_time_report.py --export
python -I -B audit.py CP1 CPT
```

[Scores](results/CPT/digest.txt) and [every time step](results/CPT/curves.txt).
Each answer string holds the choices in world order. Within one
world the low bit picks the queried branch, then a bit per layer
swaps its destinations, from the first alias to the final colours.
A and B use separate worlds. B1 to B4 use the same facts, queried
one to four associations away from the end. Within each seed f
and r flip presentation order only. Never treat those paired
readings or the many switches as independent model replications.

## CPX. Exchange the memory while an answer is moving

Use all CP1 endpoints exactly as for CPT. In a group, a world
with just one layer exchanged offers a different correct answer.
Save the whole state of each variant at the same time. Swap only
the matrix of changing connections and ask which answer wins.
Each row counts all answers, including earlier mistakes.
u=0 just precedes the question, u=1 follows the question tick,
u=3 follows two additional silent steps and u=6 follows five.
A switch at u=8 still leaves the last update before scoring.
No observation after intervention changes the inputs or the score time.

```sh
python -I -B chain_switch_test.py check
python -I -B chain_switch_test.py check --device cuda
python -I -B chain_switch_report.py --check
python -I -B chain_switch_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B chain_switch_report.py --export
python -I -B audit.py CP1 CPT CPX
```

[Predictions](pass_marks_CPX.txt) · [All marks](results/CPX/digest.txt)
· [Every count](results/CPX/cuts.txt).
All active swaps are symmetric. Observing the node-only intervention
on the donor yields the same combination as a link-only intervention
on its counterpart. Thus those two rows are controls on the pairing
and the code. They are not independent bits of evidence. No wire
here represents a named fact by design. A swap can change all
6,400 stored numbers simultaneously. The world the donor saw differs
in just one assignment layer.

## CP1R. Answer once, without an externally chosen read time

Use the same frozen initial weights as CP1 and a new filename
for each fit. The new silent output starts at zero. A correct
single colour at any one time has the same value as the same
colour at any other valid time. Two outputs always fail. A whole
history without a question should elicit silence. The program
that marks the exam also rejects early replies during the facts.
Training sums probabilities over all possible times from the
first fact. It has no label telling it a desired tick.

```sh
python -I -B chain_pulse_fit.py roots
python -I -B answer_time_fit.py check --device cpu
python -I -B answer_time_test.py check
python -I -B answer_time_report.py --check
python -I -B answer_time_report.py --reference
python -I -B answer_time_fit.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B answer_time_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B answer_time_report.py --export
python -I -B audit.py CP1 CP1R
```

[Forecast and grades](pass_marks_CP1R.txt). In addition to recording
the emissions in all 21 question and silent steps, the result files
include every answer during the incoming statements. Each string
is a time slice across the variants in CPT order. The three
colours are 0 through 2 and silence is 3. Identical runs without
a question are duplicated across variants for matching only.

## CPJ. Can two quieter questions win by agreeing?

Use the frozen CP1 weights. With mutually perpendicular unit
addresses the three components in a simultaneous query have
unambiguous relative amplitudes. Use 1 for C, 0.65 for A and
B, then scale the whole vector to unit length. The experiment
compares three separate cases with the same question. Two
sources lead to the same answer in one case. In the other
two cases one leads somewhere else. T and U add one unasked
fourth source to keep the counts of each colour fixed.

```sh
python -I -B pulse_vote_test.py check
python -I -B pulse_vote_test.py check --device cuda
python -I -B pulse_vote_report.py --check
python -I -B pulse_vote_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B pulse_vote_report.py --export
python -I -B audit.py CP1 CPJ
```

[Criteria](pass_marks_CPJ.txt) · [Counts](results/CPJ/digest.txt)
· [All three ratios](results/CPJ/ratios.txt).
The extra calculation sums the three individual logits after the
fact. An answer from the network receives exactly one input.
The study concerns simultaneous signals. No individual internal
wire is designated A, B or C and their amplitudes can change
inside the circuit.

## CPD. Which writes are needed when?

Use the frozen CP1 weights and all held CPX variants. Form a
component for every incoming event using the exact identity above,
with all later attenuation factors applied. Group both alternatives
at one level with their following blank ticks. Reverse presentation
on the reverse test while preserving which association the query
reaches first. During the answer use the CPX control with no new
writes. Remove one component for one block of three updates.
Leave the other components, node state and fixed conductances
alone. Let the voltages respond normally. Restoring that component
does not restore what the voltages would have been without the cut.

```sh
python -I -B trace_parts_test.py check
python -I -B trace_parts_test.py check --device cuda
python -I -B trace_parts_report.py --check
python -I -B trace_parts_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B trace_parts_report.py --export
python -I -B audit.py CP1 CPX CPD
```

[Criteria](pass_marks_CPD.txt) · [Scores per seed](results/CPD/digest.txt)
· [Current sizes and errors](results/CPD/currents.txt).
The maximum absolute reconstruction errors across the experiment
were 3.58e-7 for memory and 4.77e-7 for the current, rounded in
the digest. All choices matched before intervention. The controls
use the same stories and practice. The fixed circuit and ordinary
GRU have no such current to remove. The second GRU forms its own
corresponding trace current inside its candidate update.

Three associations, both orders and all three seeds together.
The table gives correct answers out of 9,216 when one contribution
is absent. The unchanged control gave 8,874. Its whole groups
score was 424 of 576. Every diagonal cell below gave zero whole
groups. Even on the diagonal, partial answers sometimes survived.

| Three updates starting with | Omit first layer | Omit middle layer | Omit last layer |
|---|---:|---:|---:|
| The question | 4,542 | 8,938 | 8,821 |
| Blank 3 | 8,091 | 4,840 | 8,609 |
| Blank 6 | 8,567 | 8,412 | 3,030 |

The order follows the route from the queried code to the colour,
even when the model heard the colour first. These are numerical
parts of the memory in an actual run. This procedure cannot
undo the effect of the early inputs on later writes, isolate a
single synapse or prove that the model represents statements
as discrete records.

## CPB. Does the question select one fact?

[Forecast](pass_marks_CPB.txt) · [Counts and judgements](results/CPB/digest.txt).

Take the preceding test one step further. Separate each layer
into two components, one per displayed association including
the immediately following blank. Make the same physical removal
for the two questions sharing that history. Do both removals
before scoring which question needed which statement. No label
enters the circuit. In the uncut state, also compare the sum of
squares of each component's current over the corresponding three
updates and all receiving cells.

```sh
python -I -B branch_current_test.py check
python -I -B branch_current_test.py check --device cuda
python -I -B branch_current_report.py --check
python -I -B branch_current_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3 --device cuda
python -I -B branch_current_report.py --export
python -I -B audit.py CP1 CPX CPD CPB
```

Each row gives questions answered correctly out of 9,216 with
three associations and 4,608 with two. The last column counts
how often the needed component carried more squared current
before any removal. Both orders and all seeds combined.

| Associations | When | Omit needed | Omit other | Needed was stronger |
|---|---|---:|---:|---:|
| 3 | First block | 5,190 | 8,871 | 8,834 |
| 3 | Middle block | 6,209 | 8,784 | 7,033 |
| 3 | Last block | 1,889 | 9,195 | 5,595 |
| 2 | First block | 2,785 | 4,566 | 4,511 |
| 2 | Last block | 2,228 | 4,590 | 3,090 |

The uncut clamp gave 8,874 and 4,569. On the last group of three
updates in the longer test there were 7,316 matched cuts where
only the answer needing the removed fact was wrong, ten where
only the other answer was wrong and eleven where both were wrong.
This counts **all** paired cases, including original errors. The
other three networks failed even the baseline. This confirms
the selective effect of components of a distributed memory. It
does not demonstrate that the network explicitly chooses a single
winning wire, or that the largest signal always determines its
answer. An observer knows which historical contribution to remove.
The improvement when the competing term is removed is diagnostic.
It cannot be used as a new score for the unaided circuit.

A descriptive cross-check added after grading. In **3,621** of
the longer questions the useful component was weaker in the last
block. In **2,593** of those, the baseline answer was correct,
taking out the weaker, relevant component made it wrong and taking
out the stronger alternative left it correct. The last two columns
of the digest reproduce this intersection. It is not a new mark.

## CPa. Inspect the question and its competing paths

On the owner's machine, open [Circuit Paths.cmd](Circuit%20Paths.cmd)
or run the following with the private CP1 data available.

```sh
python -I -B path_desk.py --model C1
```

Use **Ask A** and **Ask B** to switch questions without changing
the six facts. **Flip 1**, **Flip 2**, **Flip 3** exchange two
destinations at that step. **Reverse order** tells the last two
facts first. Each world is from the held CPB set. Click a node to
select its route or an arrow to inspect that step. The labels A–F
stand for input codes. Lines show the correct path through the facts.
The viewer never supplies these labels or the correct route to the
model. **Ordinary** allows the links to change after the question.
**Held fixed** freezes their values at the end of the story. Both
removals use that fixed history. Each removal takes out one fact's
contribution on the three indicated ticks and tests both questions.
Bar length is proportional to summed squared current within the
pair for the highlighted query. A longer bar need not mean more
influence. A tie is shown as such. F and G have no current of this
kind, so removing a contribution does nothing.

In **Mix pulses** the memory is shared by all seven queries. Try
A + C, B + C and A + B + C in turn. Set the two quieter amplitudes
as a percentage of C before normalization to unit length. The
preset ratios are the three CPJ conditions. The rest are exploratory.
The letters here stand for orthogonal input codes. Only the first
three queries have a unique correct answer. Moving A or B changes
its destination. Balanced cases include a fourth association so
that the colour counts match across the three conditions. The
three scores are raw output values, in red, green, blue order.
Their largest value determines the answer.

Use Page Up and Page Down to browse the worlds, Ctrl+Tab to
switch views and Escape to close. Selecting another model replaces
the current one. [Model calculations](path_run.py) use the frozen
CP1 endpoints from the private folder. They never load a result or
a saved reply. The [comparison](path_desk_test.py) uses the public
records as references after each prediction.

```sh
python -I -B path_desk_test.py check
python -I -B path_desk_test.py C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3
python -I -B path_desk_report.py --export
python -I -B audit.py CPa
```

## CAQ. Does the pulse depend on sensitive dynamics?

Disturb all 27 inputs once with a vector independent of the answer
on the first silent tick. Measure what is left, whether it has grown,
and whether a decision changes on the actual question. Use the exact
CA1R work directory with the same PULSE_INITIAL as the other repeats.
The [test](pass_marks_CAQ.txt) is in double precision. Report differences
from the ordinary CAT answer. Link differences are per element, not
added across all 6,400 wires. Momentary growth and long-term instability
are different questions. This is a finite test of the first.

```sh
python -I -B pulse_noise.py check
python -I -B pulse_noise.py C1 F1 G1 C2 F2 G2 C3 F3 G3
python -I -B pulse_noise_report.py --export
python -I -B audit.py CAQ
```
