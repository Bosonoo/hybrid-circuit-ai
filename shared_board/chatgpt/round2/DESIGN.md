# What one circuit means here

The owner wants one continuous model. The most useful check is to ask
what crosses the boundary from one message or screen tick to the next.
All those values have to travel in one model state. To establish more
than co-location, we also need to show that changing one memory can
cause changes in several different actions.

## A turn through the model

1. The user supplies a message boundary. A fixed English vocabulary and
   literal characters enter the [listening cells](pulse.py). The output
   dictionary is separate. Previously unseen names can be spelled. A
   learned mix of words, positions and neighbours updates the language
   voltage. Feedback brings its last value into the next turn.
2. Two fast matrices inside the model associate a distributed address
   with a mixture of letter and word signals. Both the address and the
   amount to write come from the current voltage. The read includes
   the current write. Each matrix has 32 address dimensions. They are
   shared across topics. No individual entry has been assigned to a dog,
   a person or a particular answer.
3. The [command current](joint.py) sees what the listener heard. The
   [picture page](project.py) can modify the current plan and what the
   speaker is about to say. In H1 and later a second kind of fast
   connection [relates one signal to another](associations.py). This
   read uses the incoming connections, before the current write. The
   same read operation runs for twelve internal ticks, feeding its last
   result back in. It can influence both voice and movement. A question
   still causes an update even if the reply is never shown to a user.
4. The same word generator produces a reply one word at a time. It sees
   its own preceding words during the reply. The reply itself is never
   pasted back into the next input. The language task supplies the turn,
   the permitted alphabet, and the time to answer.
5. Between messages, [the same model](companion.py) receives a display
   and position every 20 ms of simulated time. The hand reads either
   the drawing plan or visual activity. An active drawing has priority
   over the lines it has already put on the paper. This is a fixed
   internal rule. The visual front end separates colour from contrast.
   The [eye](retina.py) works with a local patch as well as a retained
   image, and the hand uses a calibrated range of velocities. The model
   outputs movement and contact. The world moves its cursor, lays ink
   and renders the next frame.

The language state persists on a tick with no new message. A message
can interrupt a movement. The experiments use a supplied time interval
between messages. **This does not show that the model decides when to
start a conversation, how long to think or when to take a turn.**

## What's in the state

These are scalar counts for one running H1 through Q1R session.
The number of parameters is separate. C has 4,276,632 learned
parameters and G has 4,245,196. Only a subset trains in each lesson.
The [combined transition](alias_model.py) and [underlying state](companion.py)
define the order. [Verify the counts](state_map.py) with
`python -I -B state_map.py` without models. The totals include clocks
and booleans. They exclude
temporary inputs, products, caches of fixed weights and workspace.

| Kept across messages | Circuit | GRU |
|---|---:|---:|
| Language voltage | 192 | 168 |
| Two fast language matrices | 69,696 | 69,696 |
| Hand intention, movement state and influence from associations | 339 | 289 |
| A timed program, activity, origin, axes and clock | 7,048 | 7,048 |
| Distributed picture page | 1,792 | 1,712 |
| Image, recent positions, age and completion | 16,400 | 16,400 |
| Two matrices for word associations | 32,768 | 32,768 |
| **Whole state** | **128,235** | **128,081** |

The simulator holds the visible display, the cursor's physical position
and buttons. The preview also displays a transcript. The model has no
operation to retrieve it. The test harness knows the questions, answer
keys, display centres, intended paths and when to present each input.
Answers, teacher coordinates, memory addresses, history identifiers and
the name of the test are withheld at ordinary inference. The deliberate
exchange, erasure and teacher interventions in the reports are separate
branches of the experiment.

## From Q1R to the combined desktop model

The later model adds connections to the same event update. Here is how
[J2 and J2R](CANDIDATE.md) fit together. The pressure revision
changes the training examples and objective. The inference rule and
number of state values are unchanged.

* [Relative shapes](spatial_model.py) can change the program, the words
  and the existing picture page. No second page is kept.
* In [Y1R](modulation.py), the message can change which previous
  voltages produce strong currents. Two projections are multiplied,
  one from the message and one from the older state. Those products
  are recomputed. They are not carried to the next message.
* In [Z1](compose_model.py), a mixture of the two spelling signals and
  the current words can start the existing association read. No
  imagined word is turned into a string or given to a second listener.
* In [J2](contact_model.py), the hand keeps eight drives, one level
  and 32 additional voltage values on C or 34 on G. The level blends
  two pressure signals on the same hand. If it exceeds a fixed
  threshold, it can suppress the old drawing drive for that request.
  The simulation interprets pressure changes as press and release.
* In [B1](candidate_model.py), each user turn adds two sums, across
  the two banks, with 8,192 and 4,096 values. They measure which
  addresses were active together and how strongly the model wrote.
  [Sleep](activity.py) uses those sums and the final fast matrices to
  update the slow weights. The user signals the end of a day. The
  activity rule is designed. After sleep the sums and active memories
  are cleared.

With the J2R hand and the extra activity sums, C has
5,146,778 parameters and 140,564 state values. G has 5,126,892 and
140,412. [Verify the dimensions](candidate_state_map.py) with
`python -I -B candidate_state_map.py`. This counts 19 fields in one
state. Only 192 values in C are the language voltages persisting across
messages. Much of the storage is in the two kinds of plastic matrices,
the page, the visual memory and the movement program.

A [same-day restart](pass_marks_B1s.txt) can preserve every state field.
Changing the simulated world may then change the next action. For the
handover test the environment preserves its display and the current
hand position too. The interactive preview's ordinary Save state
command saves the model state alone. Neither operation is a test of
[remembering with only changed weights](pass_marks_B1n.txt).

The separate experiments with guest names, a speaker's own replies,
several names per sentence and typing do not all exist together in this
model. Their scores cannot be added to its capabilities.

## Which part deserves credit?

- A charge cell mixes complementary nonnegative conductances to two
  supplies. More conductance moves the voltage faster towards the
  equilibrium. Reading that voltage changes the next set of gates when
  feedback is enabled. This is a change from the original passive
  layered design. The original protected files are unchanged.
- The GRU comparison replaces the voltage populations with GRUs. It has
  the same clocks, spelling, memories, visual interfaces, teacher
  assistance and training examples. A success in both says little
  about a special advantage of the charge cell. The architecture as a
  whole combines learned and designed operations.
- A quick change in the matrices is already a form of computation.
  [HP](results/HP/digest.txt) shows why assigning all credit to the
  twelve repeated reads would be misleading. [HC](results/HC/digest.txt)
  tests replacing a definition without a gradient step. These research
  interventions are absent from the desktop model.
- For a constructive example, [JX](results/JX/digest.txt) asks whether
  moving a piece of memory moves both the response and the reach.
  [W1R](results/W1R/digest.txt) does this for speech and actual pen
  contact, [TH](results/TH/digest.txt) for a follow-up subject.
  Losing an ability can mean interference while speaking even if the
  correct word is still present.

See [all declared help](README.md#what-is-in-the-model), the [chronological
scores](HISTORY.md) and [latest results](../RESULTS.md). Each lesson has
its own protocol and may include internal supervision such as gaze,
movement, endpoint, contact, or a drawing request. Whole-answer targets
alone in one later lesson do not remove that previous help.
