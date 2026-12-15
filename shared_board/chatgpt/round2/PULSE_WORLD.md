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

## Watch a message go through the actual model

On the machine with the private PW1 files open
[Circuit Pulse.cmd](Circuit%20Pulse.cmd). Pick one of the example
sentences, then press Send. The light and dark cells are measurements
made during the ordinary response. They do not predict an ideal answer.
The default C1 is the first circuit run, fixed before scoring. The
preview also shows mistakes. It only understands a small alphabet
and the phrases in the practice world.

1. Send `My dog's name is Rex.` and then `What is my dog's name?`
2. Select a cell and switch between **Pulse**, **+1**, **+2** and
   **+3**. Only the first of those steps receives the message.
   The other three steps let the circuit run. Teal means positive,
   orange negative. Pick a cell to see its old and new value.
3. The largest outside input is one connection in this tick.
   The other 78 outside inputs can reinforce, attenuate or reverse
   it. Add the external sensor, self and outside sum to obtain
   the target. The cell keeps the fraction shown of its previous
   value and takes the remainder from that target. Numbers are
   rounded on screen. Colours use a square-root scale.
4. Turn off **Show pulse** to see the paper. Try one of the picture
   requests. The drawing is determined by the network's actual reply.

No rerun or separate network is involved in the display. A read-only
hook observes the inputs and outputs of the pulse step already in use.
It keeps four snapshots for the **last message only** in memory. These
values are never used by the model. The UI displays the conversation
in memory. A saved session contains only the model, vocabulary, name
of the run and current state. This state can encode private facts.
Use invented data. The temporary option neither reads nor writes a
live visit. Each model has its own file under the private
`preview/PW1` folder. Start fresh clears only that model's visit.

```sh
python -I -B pulse_desk.py --temporary
python -I -B pulse_desk.py --name F1
python -I -B pulse_desk.py --name G1 --temporary
python -I -B pulse_desk.py --name P1 --temporary
```

F is a circuit without changing links. G and P show GRU hidden
values and their changes. Those controls use different equations so
there is no circuit current breakdown for them. None of the controls
is running alongside the chosen model during a live visit.

[Viewer agreement plan](pass_marks_PWa.txt). To check the viewer on
untrained examples run the first command. After scoring PW1 and
exporting its public evidence, use the remaining commands to check
all twelve actual networks. The tests never touch live saves.

```sh
python -I -B pulse_desk_test.py
python -I -B pulse_desk_test.py --real
python -I -B pulse_desk_report.py --export
python -I -B audit.py PWa
```

## Follow one wire

On the machine with the private packages, open
[Circuit Wires.cmd](Circuit%20Wires.cmd). This starts a temporary
PW1 C1 session. It does not load or change any saved conversation.
Use the same examples, or send two statements with different names.
Select **+1**, click a receiving cell and choose **Largest outside**.
Read the number after **From**, then choose that numbered sender in
the list. Now go back to **Pulse** and follow that pair up to **+3**.

* The signed coefficient uses the stored value at the **start** of
  the step. Multiply the coefficient by the sender's output to get
  this wire's signed contribution. The new stored value comes into
  play at the next step. On a fresh circuit the first pulse can
  alter that history even when the sender's output was zero.
* The comparison on the last line concerns other cells only. The
  sensor and the receiving cell's own signal are separate. Select
  **All inputs** for the whole calculation. A large current alone
  does not tell us which word or action the model will choose.
* **Largest outside** recalculates the largest absolute contribution
  at each step. The sending cell can change. If tied, a single
  representative appears. A numbered selection keeps the sender.
  The receiving cell stays selected until another is chosen.
* In F the coefficient is fixed. In the two GRU arms there is
  only a display of hidden values. The console tests use private
  throwaway copies for pause and resume. The launcher keeps no
  conversation or state on disk.

[PWb checks](pass_marks_PWb.txt) reconstruct all signed transmissions,
voltages and local histories in double precision. The first check
uses untrained networks. The second group checks the original pulse
model. The final group requires the private PW1R packages and
public PW1R evidence as well.

```sh
python -I -B wire_desk_test.py
python -I -B wire_desk_test.py --real --model PW1
python -I -B wire_desk_report.py --first --export
python -I -B wire_desk_test.py --real --model PW1R
python -I -B wire_desk_report.py --export
python -I -B audit.py PWb
```

## PW1R. A local change at each end of a wire

[Protocol](pass_marks_PW1R.txt) · [Earlier weights on an added pair of readers](checks/PW1R/digest.txt)
· [Local dynamics](pulse_local.py)

The current can still go through the wire when the circuit keeps that
wire's balance unchanged. A node learns how readily its activity
affects future connections. For incoming sensor s, old activity a
and update u (as in [CA1](CASCADE.md)) use six numbers per node.

```text
r = 1.5 sigmoid(log(2) + bias + b s + c |s| + d a + e u + f |u|)
event_ij = 0.42 (r_i u_i) (r_j u_j)
```

For C, s is the saturated local input and a is the saturated outgoing
voltage. For the GRU with plastic connections, take s from the input
projection of its candidate, without offset, and a from the previous
outgoing activation. Every coefficient including the bias starts at
zero. The initial multiplier is one. The event remains bounded by
0.945, and the link balance by one. The transient uses the old
balance, so the new value influences the next tick. Both models add
480 trained values, no live memory. F and G have no changing links
and no extra weights. The four counts are 709,758, 709,278, 704,985
and 711,280. Fit uses all the original PW1 steps and their targets.

Use a private work folder with the first PW1 files for initialization
and evaluation. The inputs for training are the old **initial**
weights alone. They must match the earlier initial fingerprints.
The tests below use a shorthand for the twelve run names.

```sh
runs="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
python -I -B pulse_local_exam.py earlier $runs
python -I -B pulse_local_report.py --earlier --export
python -I -B pulse_local.py roots
python -I -B pulse_local.py check --device cpu
python -I -B pulse_local.py check --device cuda
python -I -B pulse_local.py $runs
python -I -B pulse_local_exam.py evening $runs
python -I -B pulse_local_exam.py morning $runs
python -I -B pulse_local_exam.py exam $runs
python -I -B pulse_local_exam.py extra $runs
python -I -B pulse_local_report.py --export
python -I -B audit.py PW1R
```

For a public recount before the revision ends, the command
`python -I -B pulse_local_report.py --earlier` uses the public
PW1 replies and the added tests alone. After fitting, the evaluator
checks all saved original and revised shared initial tensors and
the counts from both the ordinary and flat versions. Flat sets
each local multiplier to one. The two answers cannot change one
another. Flat is strictly an offline test of trained reliance.

### What the local multiplier changed

[Revised scores](results/PW1R/digest.txt) · [Same streams before revision](checks/PW1R/digest.txt)
· [Predeclared decisions](pass_marks_PW1R.txt). All six reading streams
per model. Table entries pool counts across training seeds and the
three reading pairs to show magnitude. A pass requires each seed on
each applicable pair. Short visits are 6–20 turns. Long ones have
30–48. Whole visits require every answer and movement to be exact.

| Measure in % | PW1 C | PW1R C | F | G | P* |
|---|---:|---:|---:|---:|---:|
| Told answer, short | 87.74 | 88.31 | 12.52 | 16.36 | 7.42 |
| Entire short visit | 70.88 | 71.77 | 7.37 | 8.91 | 4.46 |
| Told answer, long | 72.22 | 72.07 | 11.16 | 13.12 | 6.86 |
| Told after at least 11 turns, long | 45.58 | 47.66 | 8.46 | 9.55 | 5.29 |
| Entire long visit | 8.82 | 9.65 | 0 | 0.02 | 0.01 |
| Corrected picture, short | 92.59 | 93.07 | 2.64 | 11.94 | 0.17 |
| Unseen picture named, short | 58.88 | 55.90 | 47.87 | 52.86 | 38.42 |
| Unseen picture from memory, short | 51.60 | 51.08 | 0.17 | 0 | 0 |

C is the circuit with changing wires. F is the fixed circuit and
G is the ordinary GRU. P is the GRU with the same temporary state
budget as C. All three controls used PW1R's practice examples.
Treat P* as diagnostic because of the [failed training replay](#pvr-the-two-stopped-pw1r-reads)
and [copied-state check](#pvs-questions-from-a-copied-state) on P2.
F and G are independently checked. Unseen here means one of
eight combinations of things seen separately. The question
mixture varies between short and long tests.

**The main difference is in the weakest run.** PW1 C1 missed
the corrected picture threshold on the fresh set at 473/530.
PW1R C1 reached 500/530 there. All revised circuits met V0 and
B1–B8, including all 129 save-and-reopen comparisons per seed.
The six sample replies and 959 later answers in other histories
repeated exactly, with identical final state on CPU. Against
the answer key those 959 scored 918, 913 and 924. The state
includes the link values. Saving only learned weights is a
different test. There is no release claim for a real desktop.

**Why I would keep the links, and keep testing the write rule.**
On short readers C got 71,506/80,973 told answers. Reading after
one tick gave 18,580. Erasing only link changes before each message
gave zero told answers and zero of 4,590 corrected drawings while
immediate named drawing still scored 94.50%. Erasing only voltages
gave 32,361 told answers. Returning the new multiplier to a fixed
one after training gave 51,962. The trained network relies on both
the links and the sensitivity of a write. This intervention uses
weights trained to expect that sensitivity. The fair comparison
for improvement is against PW1 trained without it.

In that comparison the circuit got 840/8,703 complete long visits
versus 768. The 15% mark was missed by every run, and its rate
for long questions about told facts barely moved. The prespecified
gain (I) was missed. I incorrectly predicted L and predicted B5
for P. All other family predictions on PW1R held. C passed A, S,
M, D and K among the added checks. It missed N, R, H, U, L and I.
The fixed circuit and plain GRU passed V0, B5 and B8. P repeated
V0 and B8 only in the diagnostic. The original PW1 forecasts for
the added pair all held. Neither the intervened readouts nor
the comparison on saved states count as independent training.

## PVR. The two stopped PW1R reads

[Before seeing the other scores](pass_marks_PVR.txt) · [Evidence](results/PVR/digest.txt)
· [Compare both devices](device_replay.py) · [Restore without overwriting a record](replay_evening.py)

Each evaluation first checks the weights, training record, final
input batch and archived end state. Then it recomputes that state.
The original CPU evening command and CUDA exam above each stopped
at P2 after the first seven runs, in that second check. Repeating
`pulse_local_exam.py evening P2` also stopped. Default commands
retain this check. Both apply the original single precision tolerance
of 0.0015 plus 0.004 times the magnitude of the recomputed number.

P2 is the GRU control with temporary links in PW1R. Of 16 final
practice histories, replay missed 13 on CUDA and 14 on CPU.
Of 1,280 cells and 102,400 connections, CUDA missed 91 and 25,555.
CPU missed 153 and 40,983. The largest cell error was 2 on both.
On 129 conversations starting from rest, the devices differed on
17 out of 1,867 replies and 82 final states. CPU got 629 replies
right and GPU 630. These are the same 129 tests used for restart,
including 10 named and 5 recalled held pictures among the generated
questions. All other 23 models in the comparison passed all three
checks. The forecast of a GPU pass for P was wrong.

To reproduce the interrupted measurements after the two stops,
use the following commands. They require private weights and a
copy of the archived outputs. Run the independent public check
with `python -I -B audit.py PVR` alone. The export compares any
existing record exactly, including the hashes from both devices.
A different device can produce different hashes.

```sh
python -I -B device_replay.py --export
python -I -B audit.py PVR
export PVR_RECORDED=PW1R_P2
python -I -B replay_evening.py
python -I -B pulse_local_exam.py morning $runs
python -I -B pulse_local_exam.py exam P2 C3 F3 G3 P3
python -I -B pulse_local_exam.py extra $runs
python -I -B pulse_local_report.py --export
python -I -B audit.py PW1R
```

The opt-in applies only to this particular P2 failure on CUDA.
It requires all training and state hashes and exactly the same
failed comparison for every row and both state components. The
archived final state is used only in the V0 comparison. The
evening process checks on CUDA, moves the weights to CPU, checks
the hash again and starts at rest. Its first seven evening records
and snapshots must match before it can save the missing five.
The morning process starts from disk. The affected GRU result is
diagnostic only throughout, even if a separate score passes.
Keep the same flag for the remaining PW1R measurements on this
hardware, then run `unset PVR_RECORDED`. No such flag applies to
other training runs or other checks. No score changes the failed
replay into a success.

## PVS. Questions from a copied state

[Protocol](pass_marks_PVS.txt) · [Recording script](replay_scores.py)
· [Independent counter](replay_scores_report.py)

After the training-state check, the direct comparison during the
picture test stopped on the same PW1R P2 GRU. The first seven
completed trials are kept. To reproduce the stop, leave the PVR
variable above set for PW1R and run
`python -I -B picture_compare.py PW1R $runs`. An independent
observer now counts the discrepancies on every direct comparison
of all twelve models, including exact changes of any predicted
character and of the visible reply after applying the usual stop.
No choice is replaced by the direct output. The original commands
still check and stop at the first violation by default.

Run the following after the original stop, with the same PVR
setting. The first step checks that the original seven drawing
results and their state hashes are unchanged. For the two name
tests use the same questions, order and batch sizes as the
standalone measurements. For N the single precision comparison
is supplementary. The original double precision scores stand.

```sh
python -I -B replay_scores.py DPA $runs
python -I -B replay_scores.py PWE $runs
python -I -B replay_scores.py PWN $runs
python -I -B replay_scores_report.py --export
python -I -B audit.py PVS
```

Then use the reporting steps of DPA, PWE and PWN, and
`python -I -B replay_scores_report.py --join` to cross-check
the recorded replies and available numerical summaries. The
state comparison in PVR and these presentation comparisons test
different things. Failing either remains visible, even if the
answers agree for a particular question.

[Results](results/PVS/digest.txt). C, F and G passed every check
on every seed. P2 failed A on 17/64 batches. Reading the history
again changed 32,124 of 34,867,200 scores beyond tolerance, with
maximum difference 0.0002139589. No best token or decoded answer
changed. We reproduced all seven earlier completed records and the
first stop at 3,664/544,800 scores over tolerance. E and N passed
on every model. I wrongly expected E to fail on P with changed
answers. On the separate single precision N check, P2 changed 254
best tokens and 37/288 whole answers. The double precision comparison
for N was clean. This does not repair the failed training check.

## PWE. What did a connection remember?

[Pass marks](pass_marks_PWE.txt). Start with a dog, a cat and a
picture. Change the dog and the picture in four otherwise identical
conversations. Each final line and each of the four questions stays
the same. We want to know what has to change in the circuit to
make it remember the other dog and picture, with the same cat.
Transfer all or part of the other state before asking. A correct answer
must have the right spacing and end. The drawing must be exact.

There is another way to test how much two memories interact. Suppose
they make independent changes to the state. Start at the same state
s00. One change gives s10 and the other s01. Then we would expect
the two changes together to give s10 + s01 - s00. Test that formula
using all four corners in turn. Clip to the allowed range. None of
those three inputs contains the missing pair of corrections. Try
adding and averaging without subtracting too. This operation is
done by the researcher. Only the normal reads and writes take
place inside the model. Even a perfect intervention result does
not mean the model chose to compose memories.

```sh
python -I -B pulse_edits.py check --device cpu
python -I -B pulse_edits.py check --device cuda
runs="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
for v in PW1 PW1R
do
  python -I -B pulse_edits.py $runs --source $v
  python -I -B pulse_edits_report.py --source $v --export
done
python -I -B audit.py PWE
```

The generator cross-checks every reference reply independently with
the original grammar. It verifies the two changed messages and
unaffected cat. No blank separates turns. Practice has at most
20 messages per visit. Each test has 24, then one of four questions.
The ordinary history and each intervention are read independently.
The public recount verifies input fingerprints and every whole
swap. The first group always illustrates the result, correct or not.

## PWX. Which messages need several paths?

[Plan](pass_marks_PWX.txt) · [Restricted steps](pulse_select.py)
· [Scoring](pulse_select_report.py). Take the PWE conversations
and repeat the full state and every answer before making comparisons.
Keep the four questions independent. Test each of two time windows
on a separate run.

* **Edit.** Restrict the signals for the two corrected statements.
  Stop altering the circuit before the next message. A and U use
  turns 22 and 23. B uses 4 and 5. These locations are supplied by
  the experimenter for the diagnostic only. Does a failure to write
  survive the following ordinary messages?
* **Ask.** The full state of the model at the end of each visit
  is intact. Restrict the signals for just the four ticks of one
  question. Does reading a fact require all these links?

Select incoming connections by row and outgoing connections by
column. Preserve each cell's own signal and its sensor. Select on
the absolute size of the current signed contribution. Do this
again on each affected step. Subtract the sum of discarded signals
from the ordinary target drive. Keep the load and the rules for
the changeable connections. The new voltages can then change those
connections. No change to the fixed words, output or clocks.

G and P still receive their ordinary reset and carry inputs. For
the candidate value, multiply each fixed state contribution by its
receiver's reset before ranking. In P combine the fixed and local
contribution on each pair before doing that. The term with no
source cell stays. Restricting the candidate leaves other paths
in the GRUs. An equal count of retained connections does not mean
an equal amount of information.

Random controls use the same count as the strongest tenth. Their
stream starts with 851970 plus 1000 times the seed, 100 times
the zero-based A B U index and the zero-based 48-visit batch index.
Add 50000 on edits. On each step a random score per connection
is shared by all four variants of a story. Questions also share it.
A new random sample is drawn on the following step.

```sh
python -I -B pulse_select.py check --device cpu
python -I -B pulse_select.py check --device cuda
runs="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
for v in PW1 PW1R
do
  python -I -B pulse_select.py $runs --source $v
  python -I -B pulse_select_report.py --source $v --export
done
python -I -B audit.py PWX
```

These intervention experiments make all contributions
before selecting. They measure what happens when part of a learned
calculation is withheld. They do not show the cost or accuracy of
a new model trained with fewer connections.

### Does keeping only the strongest path work?

[PW1R outcomes](results/PWX/second.txt) · [Original PW1](results/PWX/digest.txt).
Ask for the dog's new name, the revised picture in words and
its complete pen path from independent copies of the same state.
Here is how often the circuit got all three after 24 messages.
There are 2,304 histories per column across seeds, including four
variations per group. Change only the question ticks unless the
last row specifies the corrections. The sensor, self effect and
update of link histories remain in place in every row.

| Signal restriction | A recent | B early | U unfamiliar picture |
|---|---:|---:|---:|
| All signals | 2,201 | 1,831 | 1,247 |
| One strongest exit per sender | 0 | 0 | 0 |
| Everything except that exit | 1,988 | 953 | 1,018 |
| Eight strongest exits per sender | 371 | 12 | 107 |
| Eight strongest inputs per receiver | 1,385 | 534 | 670 |
| Eight random inputs per receiver | 0 | 0 | 0 |
| Silence outside currents during questions | 0 | 0 | 0 |
| Silence outside currents during corrections only | 1,947 | 1,607 | 1,061 |

With the same 640 outside contributions per tick, choosing eight
per receiver gave 442 / 491 / 452 triples on A against 96 / 185 / 90
when choosing eight per sender. The same ordering appears on B and
U for each seed. This is a descriptive comparison of two cuts.
The predeclared comparisons of each with random choices, X and Y,
both passed on A. I expected Y alone of those two. I also expected
R and I. R missed because removing only the largest exit reduced
correct dog answers from 762 to 624 of 768 on seed one. The incoming
comparison (I) failed on every seed. All other predictions held. No family passed a
mark on B or U. The A controls had only 3, 6 and 0 intact triples
for F, G and diagnostic P.

Only 48 intact cases on A also answered the question about the
unchanged cat. None of the registered edits protected that fact.
The experiment leaves open whether a network trained with fewer
inputs per receiver could make up the remaining loss. The model
used here formed all its signals before the experimenter silenced
some of them. There is no demonstrated saving in compute.

## PWN. Keep the other name too

[Eight conditions](pass_marks_PWN.txt) with the two roles reversed
and two wordings for every question. End the story on each branch
and ask separately, so a response never teaches the model a name.
A second measurement tries subtracting the effect of another name
as measured on an otherwise identical conversation with a different
first name. A success would show an accessible difference. A failure
could reflect nonlinear mixing, a damaged memory or a bad read.

The grader uses double precision and checks every result against
the corresponding single-precision reply. It checks direct playback
against taking a copy after the common prefix, with maximum absolute
and relative tolerances of 1e-8 and 1e-7, and requires identical
tokens in those double-precision checks. The single-precision log
reports logit disagreements above 0.0005 plus 0.003 times the
absolute reference value. These numerical checks concern different
batch shapes, not separate fits.

```sh
python -I -B pulse_names.py check --device cpu
python -I -B pulse_names.py check --device cuda
runs="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
for v in PW1 PW1R
do
  python -I -B pulse_names.py $runs --source $v
  python -I -B pulse_names_report.py --source $v --export
done
python -I -B audit.py PWN
```

### Which name can still be read?

[PW1R counts and wording breakdown](results/PWN/second.txt).
Here each column counts individual exact answers across both pet
orders, both ways of asking and three training seeds. The last
column requires **both** questions right in **both** versions of
the story. An unknown second pet requires the exact refusal.

| What happened after giving the first name | First /4,608 | Second /4,608 | Both stories /2,304 |
|---|---:|---:|---:|
| Nothing | 4,608 | 3,927 | 1,912 |
| A greeting | 4,608 | 3,920 | 1,909 |
| Two greetings | 4,608 | 3,919 | 1,911 |
| A picture and a greeting | 4,608 | 3,905 | 1,900 |
| Second pet named | 654 | 3,640 | 53 |
| Second named, then a greeting | 637 | 3,632 | 54 |
| Second named, then corrected | 122 | 4,491 | 4 |
| Second named, then the first corrected | 4,496 | 180 | 46 |

The first name survived all the neutral turns. Giving the second
pet a name was enough to cause most of the failures. Correcting
just one pet swung the answers towards whichever had changed last.
The fixed circuit, ordinary GRU and diagnostic changing-link GRU
got 121, 113 and 68 first names right after the second was named.
They were already weak on a single name. No family passed a PWN
mark. I predicted A and F for C. In seed 1, dog first, wording 0,
only 57/384 unknown cats got the correct refusal in S. A therefore
failed and F requires A. Hand edits to recover an earlier answer
also missed. These scores show what the circuit can retrieve.
A hidden copy could still exist somewhere in its state.

## PWF. How often did the model face two names?

[Definitions](pass_marks_PWF.txt). Count questions for a named
person or pet when only one named role is known, when several are
known and the last name given is requested, or when an earlier name
is needed. A correction makes that role the most recent. Read the
reference turns to label the counts after training. No name role
is supplied to the actual network. Here is the full rebuild.

```sh
python -I -B pulse_frequency.py 1 2 3
python -I -B pulse_frequency_report.py --export
python -I -B pulse_frequency_report.py --later --export
python -I -B audit.py PWF
```

The ordinary public audit checks the practice fingerprints and
recounts the held replies. To independently regenerate all 54,000
practice batches from public code and verify the published counts,
run `python -I -B pulse_frequency.py 1 2 3 --check`. No weights
or service account needed. The optional `--later` export above
uses the revised network's public results.

## BN1. Put the questions in a different order

[Predictions](pass_marks_BN1.txt) · [Inputs](binding_book.py)
· [Practice checks](checks/BN1/practice.txt). This is a new task
limited to learning multiple names. Use the first pulse design and
its exact **initial** tensors with no adaptation from trained weights.
The original mixed tests and their one revision are separate.

Each user message and required reply occurs the same number of times
in each arm of this comparison. The second order delays the questions
until the group has heard all the names. Both receive a correction of
every name later, and a question with no known answer. The model sees
only the messages. Here is the difference on a single example, leaving
out the second round of corrections and the end of the visit.

| Turn | A | B |
|---|---|---|
| 1 | Tell the dog's name | Tell the dog's name |
| 2 | Ask about the dog | Tell the cat's name |
| 3 | Tell the cat's name | Ask about the dog |
| 4 | Ask about the cat | Ask about the cat |

We preserve all 18,000-step PW1 results. This test fits both orders
for 12,000 steps using the original schedule over the shorter length.
There are 49,152 prepared pairs of visits per seed, 16 per batch.
Each of three seeds has a different set of lessons. The data checker
visits all 98,304 stories for that seed in both orders, replays
every reference reply through the earlier grammar and checks the
two sets are permutations within each story. Every practised
name-role pairing occurs. Each name appears with four of the six
roles. All test pairings come from the other two roles. The planned
tests also include four roles, a 24-turn delay, and changes phrased
in a new way. No label identifies the role or which reply matters.
The question and statement both use ordinary words.

Use the private PW1R_initial.pt made by `pulse_local.py roots`. This
file has all twelve PW1 starts, **without** PW1R's additional
coefficients, and no trained weights. For public practice verification
with those same starts use `binding_fit.py verify` in place of
`record`. The measurements after fitting use double-precision replay.

```sh
python -I -B binding_fit.py record
python -I -B binding_report.py --before --export
python -I -B binding_fit.py check --device cpu
python -I -B binding_fit.py check --device cuda
python -I -B binding_eval.py check --device cpu
python -I -B binding_eval.py check --device cuda
runs="C1 F1 G1 P1 C2 F2 G2 P2 C3 F3 G3 P3"
for arm in A B
do
  for run in $runs
  do
    python -I -B binding_fit.py "$arm$run"
  done
done
python -I -B binding_eval.py $runs
python -I -B binding_report.py --export
python -I -B audit.py BN1
```

### What happened when the question moved

[Every seed, intervention and forecast](results/BN1/digest.txt) ·
[First two versions and the models' actual replies](results/BN1/examples.txt).
Here is one failure in the first example of C, adjacent, seed 1.

> My dog's name is Hugo. My cat's name is Jack. No, my dog's name is Ava.

Starting from the very same state, the model called the dog Ava,
the cat Ava and the unnamed sister Ava. When the correction was
Lucy, it used Lucy for all three. The wording of the replies was
good. Only one name belonged to the right subject.

The two lesson orders used identical messages, assignments and
targets. The table pools exact answers over three circuit seeds.
“Latest” means the role named or corrected last. The other people
and animals already introduced are “earlier”. Unknowns require
the exact refusal. Pairs require all answers in both stories.

| Task | A latest | A earlier | A unknown | B latest | B earlier | B unknown |
|---|---:|---:|---:|---:|---:|---:|
| S. One role | 1,152/1,152 | – | 0/1,152 | 747/1,152 | – | 0/1,152 |
| P. Two, no change | 1,151/1,152 | 1/1,152 | 0/1,152 | 357/1,152 | 414/1,152 | 0/1,152 |
| C. Two, one changed | 1,122/1,152 | 6/1,152 | 0/1,152 | 132/1,152 | 224/1,152 | 0/1,152 |
| W. As C, new wording | 1,121/1,152 | 6/1,152 | 0/1,152 | 134/1,152 | 222/1,152 | 0/1,152 |
| L. As C, 24 more turns | 4/1,152 | 10/1,152 | 367/1,152 | 0/1,152 | 0/1,152 | 280/1,152 |
| T. Three, one changed | 1,058/1,152 | 10/2,304 | 0/1,152 | 5/1,152 | 5/2,304 | 0/1,152 |
| Q. Four, one changed | 1,007/1,152 | 20/3,456 | 0/1,152 | 1/1,152 | 0/3,456 | 0/1,152 |

No complete pairs on any panel in any of the 24 fits. Each had
192 pairs per panel. Even without the unknown question, performance
on known roles was poor. After one correction to two names, B got
218 more earlier answers but 990 fewer latest answers than A.
On the same 2,304 named questions the fixed circuit had 257 right
in A and 0 in B. The ordinary GRU had 0 in both and the GRU with
temporary connections had 5 and 0. Turning off the links between
messages reduced C on that panel from 1,128 to 1 in A and from
356 to 106 in B. M still failed because ordinary recall failed.

**A flaw in the lesson.** The [generator](binding_book.py) always
put the unknown question after all corrections and their questions,
immediately before a greeting. The test asks it at other positions.
The model could use position to predict when to decline. This is a
plausible shortcut, not a measured cause. Also, the held cases use
familiar names with new roles. This test cannot tell us which
answers the model could give on familiar assignments. It does show
that moving the questions by itself did not yield reliable transfer.

I expected S in A for C. In B I expected S P C W T K M for C and S
for F G P. All those predictions failed. No change to the pass
marks and no revision. The mixed-world PW1 and PW1R weights were
never trained on this lesson.
