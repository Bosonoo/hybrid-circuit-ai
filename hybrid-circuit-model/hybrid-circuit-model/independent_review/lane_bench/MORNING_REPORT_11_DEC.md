# Overnight report, 10–11 December

*Written overnight, 11 pm to 7:25 am. Each result was filled in as its run finished. Times are local.*

## The short version

- **Single questions now work for the GRU versions.** Asked one question from rest, H (a same-size GRU with a
  copy path) answers in proper sentences, names the subject in 86% of answers to questions it never practised, and
  66% for subjects it never heard in training at all.
- **Most of the "it can't say the subject" problem from the last two days was my test, not the networks.** Short
  questions in a test batch were padded at the front with extra line breaks, which no training record ever started
  with. Fixed, checked, and every network re-tested; the first numbers are kept beside the corrected ones.
- **Circuits without a copy path still fail; with one (E) they pass single questions.** The plain,
  capacitor-memory, notebook and held-letters circuits barely use the question, even with every letter of it held
  in front of them. Adding a copy path lifts the circuit to naming the subject in 75% of answers. The copy path is
  a direct route from what it just heard to the next letter it says. So the trouble was how the circuit *reads*
  what it is given, not memory.
- **Back and forth works for the GRU with the copy path.** After practising conversations of up to 12 turns, H
  passes every mark written down before it ran: it answers single questions, carries a subject into a follow-up
  ("What does a cat eat?" … "Where does it live?" → "A cat lives in a field."), and holds a 12-turn unbroken
  conversation together (names subjects 74% of the time against 88% fresh, loops in 1% of answers). **It passes at
  all three seeds.** It still gets facts wrong and its small talk is weak.
- **The circuit with the copy path (E) answers single questions but cannot yet hold a conversation.** It got a
  seventh of the GRU's conversation practice because each circuit update is about 5× slower. Making the circuit
  fast is now the thing that blocks progress.
- **New, from your idea at 4 am: stream practice, and it works on its third design.** One continuous flow, no
  "Q:"/"A:" cues: the network decides for itself when you have finished, answers about 300 ms later, never jumps
  into a pause in your sentence, and stays silent for a minute when nothing happens. With one set of letter inputs
  for both lanes it also names the subject (67%) and carries it into a follow-up (71%). It fails one mark: deep in a
  long conversation it drifts back to earlier subjects. Section 5.
- **What I recommend** (section 6): make the circuit's step fast, since every network that talks tonight is a GRU
  standing in for it. Try one cheap fix for the stream's drift. Then give it eyes, using your vision idea, on a
  made-up screen first (proposal_event_vision.md).

## 1. What went wrong in the tests, and what changed

(1) **Padding.** To test 265 questions at once, shorter questions were lined up with longer ones by putting extra
line breaks in front. Training always had exactly one. The networks answered from a state they had never been in.
Fix: each row now waits at rest until its own question starts. A new self-check proves a batch is answered exactly
as each question alone (difference under one millionth), for all seven network versions.

| network | names the subject, first test | corrected |
|---|---|---|
| H, conversation text | 18% | 86% |
| G, conversation text | 13% | 51% |
| G, memory pilot (long answers) | 1.5% | 45% |
| circuits (any) | 0–2% | 0–3% |

(2) **Unbroken conversation started with no line break**, so both GRUs printed only "?" for every turn. Fixed.

(3) **My mistake earlier in the evening:** I put nine jobs on the 8 GB card. It ran out of memory, the driver
stalled, and new jobs could not start for about two hours (until the driver reset itself at 7:37 pm). Rule now:
at most five jobs, check memory first, and a hard memory cap per job (a job that needs more fails cleanly instead
of filling the card; this caught two jobs tonight and nothing stalled).

(4) **A leak, found before any training:** six small-talk lines in the conversation text should not have been there
(two were test questions). Removed before training; a self-check now guards it.

## 2. Memory pilot (pass_marks_remember.txt): result

Corrected test, seed 1. M1 = the answer is cheaper after its own question than after another subject's (pass 75%).

| version | M1 (my prediction) | names subject | saves on the subject word |
|---|---|---|---|
| A plain circuit | 51% (55) | 1% | 0.04 bits |
| B capacitor memory | 53% (60) | 1% | 0.04 bits |
| C notebook | 63% (80) | 1% | 0.5 bits |
| D question's letters held lit | 72% (85) | 3% | 1.5 bits |
| G same-size GRU | **99%** (80) | 45% | 13 bits |

Pre-written rule 2 applies: *G passes, D fails: the circuit cannot use even a signal held in front of it.* D has
every letter of the question lit in front of it for the whole answer and still saves only 1.5 bits on the subject
word, where the GRU saves 13. Memory is not the bottleneck; reading is.

## 3. Conversation text (pass_marks_converse.txt): result

All at seed 1, corrected test, one question asked from rest. "Names" = the answer says the subject of the question
(pass 50%, and 3× more than when asked about another subject). "Real words" pass 90%.

| version | own question cheaper (pass 75%) | names the subject | real words | never-seen subjects named | typed through the frequency line |
|---|---|---|---|---|---|
| A plain circuit | 51% | 0% | 94% | 0% | 8.1 keys/s, names 0% |
| **E circuit + copy path** | **99%** | **75%** | **94%** | **64%** | 8.2 keys/s, names 92% |
| C notebook circuit | 79% | 0.4% | 93% | 0% | 8.1 keys/s, names 0% |
| G same-size GRU | 98% | 51% | 93% | | |
| H GRU + copy path | 99% | 86% | 94% | 66% | names 96% |

**The news of the night: circuit E passes.** It is the notebook circuit with one addition, a *copy path*: a direct
route from "what did I hear a moment ago" to "what letter do I say next". The plain circuit cannot get the subject
from the question into the answer at all; with the copy path it can, even for animals it never heard of in
training (64%). That is the same addition that lifted the GRU from 51% to 86%.

What E actually says (questions it never practised):

> **you:** Can a bear swim? **E:** Yes, a bear can swim.
> **you:** How many legs does a beaver have? **E:** A beaver has 4 legs.
> **you:** What sound does a camel make? **E:** A camel makes a loud, round and childs the sound.
> **you:** Where does a cat live? **E:** A cat lives in a blaker.
> **you:** What color is a bird? *(never-seen subject)* **E:** A bird is red.

So: right subject, right sentence shape, often wrong facts and some made-up words. H, for comparison:

> **you:** How many legs does a beaver have? **H:** A beaver has four legs.
> **you:** What sound does a camel make? **H:** A camel makes a loud roar, show-like sound.
> **you:** Where does a bird live? *(never-seen)* **H:** A bird lives in a farm or a special vigetable.

**The GRUs again at seeds 2 and 3** (trained overnight on the processor; same test):

| | names the subject (seeds 1 / 2 / 3) | never-seen subjects named | follow-up names it (no turn practice) | in a 12-turn conversation |
|---|---|---|---|---|
| G | 51 / 58 / 43% | 0 / 0 / 0% | 0 / 1 / 0% | 1 / 0 / 0% (fresh: 42–51%) |
| H | 86 / 92 / 90% | 66 / 75 / 68% | 33 / 55 / 45% | 1 / 0 / 3% (fresh: 69–85%) |

So the single-question result holds at every seed: H reliably names the subject, and the copy path is what lets
it say a word it has only just heard. And at every seed, without practice in turns, the subject is lost after
the first turn of a conversation.

Small talk is poor for both (it is 1–2% of the text): "Hello!" → "Hello!", but "How are you?" → "Doks are for your
bashes." (E) / "I'm doy and clouds…" (H).

## 4. Back and forth: practice in turns (pass_marks_turns.txt)

The single-question networks fall apart in a real conversation, where each turn follows the last with the earlier
turns still in its state. They had never practised that. So H and G practised *runs of 1–3 turns*, where half of
the later questions are follow-ups ("What does a cat eat?" … "Where does it live?") that can only be answered by
carrying the subject over.

What "talking back and forth properly" means (all written down before any result):
- single questions still work (**M1** uses the question, **M2** names the subject, **C1** real words);
- **T1** a follow-up ("Where does it live?") names the earlier turn's subject in at least half of the answers;
- **S1/S2** a 12-turn unbroken conversation stays in real words, finishes its answers, keeps naming subjects at
  least half as often as from rest, and loops (says one word over and over) in at most 10% of answers.

| | M1 | M2 | C1 | T1 follow-up | S2 naming in a conversation | S2 loops | S1 words |
|---|---|---|---|---|---|---|---|
| H before turns | 99% ✔ | 86% ✔ | 94% ✔ | 33% ✘ | 1% of 81% ✘ | — | 93% |
| **H after turns** | 99% ✔ | 85% ✔ | 94% ✔ | **73% ✔** | **49% of 83% ✔** | 28% ✘ | 84.5% ✘ |
| G after turns | 97% ✔ | 26% ✘ | 93% ✔ | 3% ✘ | 21% of 34% ✔ | 4% ✔ | 90% ✔ |
| circuit E before turns | 99% ✔ | 75% ✔ | 94% ✔ | 44% ✘ | 16% of 72% ✘ | 52% ✘ | 85% ✘ |
| circuit E after turns | 99% ✔ | 81% ✔ | 95% ✔ | 40% ✘ | 22% of 80% ✘ | 40% ✘ | 96% (but 76% finished ✘) |

**H now carries a subject from one turn to the next.** Asked about a cat, then "Where does it live?", it names the
cat in 73% of answers, and for animals it never met in training 64%. When the turn before was about something
else it never says the cat (0%), and names that other thing 80% of the time. It is following the conversation.

**But it still breaks in a long conversation.** H's 12-turn conversation (take 1):

> **you:** Hello! **H:** Hello! How can I help you today?
> **you:** What does a cat eat? **H:** A cat eats grass and plants.
> **you:** What color is a parrot? **H:** A parrot is red.
> **you:** Where does a tiger live? **H:** A tiger lives in the ocean.
> **you:** What does a librarian do? **H:** A hirr has a fries shill that has a big shill to make a shill…
> **you:** Can a duck swim? **H:** A duck can swim, bit in the dack and As a the shill…

Four good turns, then from turn 5 (it practised at most 3) it copies scraps of earlier turns and loops on them.
G (no copy path) doesn't loop but can't hold the subject either; it says a word with the right first letters,
like "A parsnip is a big cat…" for the parrot.

**Circuit E practised turns too, and it was not enough.** It got sharper on single questions (naming 75% → 81%)
but did not learn to carry a subject (follow-ups 44% → 40%), and its long conversation still collapses:

> **you:** Hello! **E:** How many legs does a chimer taste?
> **you:** What does a cat eat? **E:** A cat is a chimer taste that cleans and sure shider.
> … **you:** What sound does a cow make? **E:** A cow makes a long a long a long a long…

Some follow-ups do carry ("Tell me about elephants." … "What color is it?" → "An elep is a yummy animal…").
The circuit got 262 practice updates where the GRU got 1,750: each circuit update is about 5× slower, and it ran
out of card memory three times on the long practice runs before it worked. So it is not a fair test of whether a
circuit *can* learn turns; it is a clear sign that the circuit's speed is now what blocks progress.

**The one revision (written down before it ran):** practise runs of up to 12 turns, as long as the test.
H's copy path in training now reads only the last 256 heard characters, exactly what it can reach when
talking (checked: training and talking give the same numbers to 7 decimal places).
Result (4:15 am): **H passes everything.**

| | M1 | M2 | C1 | T1 follow-up | S2 naming in a conversation | S2 loops | S1 words / finished |
|---|---|---|---|---|---|---|---|
| **H after 12-turn practice** | 99% ✔ | 87% ✔ | 96% ✔ | **77% ✔** | **74% of 88% ✔** | **1% ✔** | **93% / 100% ✔** |

My chance for this before it ran was 35%. It cost nothing on single questions (held-out 0.873 bits per character,
its best). The 12-turn conversation now (take 1, [held out] = a question it never practised):

> **you:** Hello! **H:** Hello! I'm here to help you with your questions are sweet and sellow and eat it.
> **you:** What does a cat eat? **H:** A cat eats plants and small animals.
> **you:** What color is a parrot? [held out] **H:** A parrot is a colorful fish.
> **you:** Where does a tiger live? **H:** A tiger lives in a coop or a comfortable partion.
> **you:** What does a librarian do? [held out] **H:** A librar ares and strings like the forests…
> **you:** Can a duck swim? **H:** A duck can swim, but it can swim in the water.
> **you:** What is a guitar for? [held out] **H:** A guitar is a tool that helps people suit…
> **you:** Tell me about elephants. **H:** Guitants are a type of fruit. It has a long sting…
> **you:** What sound does a cow make? [held out] **H:** A cow makes a loud, rumbling sound.
> **you:** Is a pineapple a fruit or a vegetable? [held out] **H:** A pinean is a fruit.
> **you:** Thank you! **H:** Yes, pies, a pies, or even brown and a fine.
> **you:** Good night! **H:** Good nightan!

It stays on topic and in sentences to the end. Its faults are now ordinary small-model faults: wrong facts ("a
colorful fish"), mangled new words ("librar", "pinean"), one slip where the guitar from the turn before leaked
into the elephants ("Guitants"), and weak small talk. Follow-ups:

> **you:** What does a cat eat? **H:** A cat eats grass and heats like little fruits. **you:** Where does it live?
> **H:** A cat lives in a field.
> **you:** Tell me about elephants. **H:** Elephants are big builds that come on a raverstand. **you:** What color
> is it? **H:** A elephant is a white or brown color.
> **you:** What does a farmer do? **H:** A farmer helps people… **you:** What do they wear? **H:** A farmer wears
> a white coat and a lot of things.

**Try it yourself** (in this folder; type a line, Enter for its answer; `/new` starts a fresh conversation; an
empty line ends):

```
& "$HOME\.venvs\hybrid-circuit-cpu\Scripts\python.exe" -I remember.py chat --arm H --seed 1 --data turns12 --device cpu
```

**It holds at every seed.** Seeds 2 and 3 ran the same recipe from scratch, as the rule says:

| H after 12-turn practice | M1 | M2 | C1 | T1 follow-up | S2 naming in a conversation | S2 loops | S1 words / finished |
|---|---|---|---|---|---|---|---|
| seed 1 | 99% | 87% | 96% | 77% | 74% of 88% | 1% | 93% / 100% |
| seed 2 | 100% | 86% | 95% | 78% | 72% of 88% | 4% | 92% / 100% |
| seed 3 | 100% | 88% | 96% | 82% | 66% of 67% | 3% | 95% / 100% |

Every mark passes at all three seeds. So the night's goal, talking back and forth properly, is met by H, the GRU
with a copy path. No circuit has met it yet.

## 5. Your idea: practice as one continuous stream (stream.py, pass_marks_stream.txt)

At 4 am you asked whether a network that runs continuously should also *practise* continuously, instead of in
turns. I built it and ran it beside the turn-based version, with the same text, the same network size and the
same tests. What changes:

- **Two lanes in, like the board:** what it hears, and what it said itself. No "Q:", no "A:", no line breaks: your
  message just stops.
- **One lane out, every 20 ms:** a letter, or *quiet*. Saying nothing is a trained output.
- **Irregular timing:** your letters arrive with 0–100 ms gaps, sometimes a hesitation mid-sentence; the teacher
  answers 160–320 ms after you stop; 2–15 s of nothing between conversations.
- **It never starts over:** 128 (later 32) endless streams. Each step learns from the next 20 s of each, and the
  state carries on into the next step. Learning looks back 20 s; the state flows on.

It looks like this (\_ = a 20 ms tick with nothing):

```
heard: W_h__at__ __is_ a pai_ntb_ru_sh _made __of_?_______________________________________
said:  ____________________________________________________A paintbrush is made of a spe…
```

New marks for timing: **K1** starts 0.1–1.0 s after you stop (90% of answers); **K2** doesn't jump in when you
pause mid-sentence (95%); **K3** stays quiet through 60 s of nothing (90%).

### First run: it learned *when* to talk, not *what* to say

| | stream (cold start) | stream (warm start) | turn-based H (12 turns) |
|---|---|---|---|
| names the subject (M2) | 0% ✘ | 0% | 87% ✔ |
| real words (C1) | 70% ✘ | 74% | 96% ✔ |
| follow-up names it (T1) | 0.4% ✘ | 0.4% | 77% ✔ |
| starts 0.1–1.0 s after you stop (K1) | 71% ✘ | **100%** (median 320 ms) | told by "A:" |
| jumps into a mid-sentence pause (K2) | 29% ✘ | **0.4%** | can't |
| quiet through 60 s of nothing (K3) | **100% ✔** | **100%** | never tested |
| 60 turns in one stream | steady: 73–75% words every round | steady | not tested |

Three things came out of it:

1. **Timing comes easily.** Within a conversation it waits for you to finish, answers about a third of a second
   later, stops by itself, stays silent when nothing happens, and doesn't drift over 60 turns. None of that has to
   be scripted.
2. **Cold starts were fragile.** Training never reset its state, so it never practised starting from blank. Started
   cold, about a third of the streams broke for good (it decided to stay quiet while it should talk). Started from a
   state it actually lived in during training ("warm"), the timing marks all pass. A real board powers on from
   blank, so stream practice needs the odd "power-on" reset; the third run has one.
3. **The language didn't come.** Its answers are salad ("What does a cat eat?" → "A procker is a bot places to to
   the wares and the sourd.", after 380 ms) and ignore the question. Two causes, both mine:
   - it got 4.7× fewer learning steps than H for the same text (fixed in the second run, "stream32");
   - more important, I wired the two lanes with separate inputs, so a letter it *hears* and the same letter it
     *says* look unrelated, and the copy path has nothing to line up (fixed in the third run, "stream_shared":
     one set of letter inputs plus a "who said it" flag).

### Second run ("stream32"): more steps, same wiring: worse

32 streams instead of 128, so as many learning steps as H (1,776). It trained better (1.85 bits per answer letter
against 2.38) but, started from blank, it never settled: it talked over you on 79% of first answers, babbled
through 60 s of quiet in 14 of 16 takes, and named the subject 1.5% of the time. More steps did not fix the wiring.

### Third run ("stream_shared"): shared letters plus power-on resets: **it talks**

One set of letter inputs for both lanes plus a "who said it" flag, and a 5% chance per 20 s that a stream powers on
from blank. Nothing else changed. Started from blank, as the marks require:

| | mark | **stream, shared letters** (my prediction) | turn-based H (12 turns) |
|---|---|---|---|
| own question cheaper (M1) | 75% | **99% ✔** | 99% ✔ |
| names the subject (M2) | 50% | **67% ✔** (45%) | 87% ✔ |
| real words (C1) | 90% | **95% ✔** (86%) | 96% ✔ |
| never-seen subjects named | – | 52% (30%) | 73% |
| follow-up names the earlier subject (T1) | 50% | **71% ✔** (35%) | 77% ✔ |
| naming in a 12-turn conversation (S2) | half of fresh | **18% of 76% ✘** | 74% of 88% ✔ |
| loops (S2) / real words, finished (S1) | 10% / 90% | 1% ✔ / 93%, 100% ✔ | 1% ✔ / 93%, 100% ✔ |
| starts 0.1–1.0 s after you stop (K1) | 90% | **100% ✔** (median 300 ms) | told by "A:" |
| jumps into a 160 ms mid-sentence pause (K2) | 5% | **0% ✔** | can't |
| quiet through 60 s of nothing (K3) | 90% | **16 of 16 ✔** | never tested |

It passes every mark but one, on its first working run, and beat each of my predictions. In its own words (no
"Q:", no "A:"; the time is how long after your last letter it started):

> **you:** What does a cat eat? **stream:** A cat eats grass and leaves. *(320 ms)*
> **you:** What color is a parrot? [held out] **stream:** A parrot is red. *(240 ms)*
> **you:** What sound does a cow make? [held out] **stream:** A cow makes a loud, shermen box. *(300 ms)*
> **you:** Who works at the bakery? **stream:** The bakery help us see and learn about animals.
> **you:** What can you see there? [held out] **stream:** The baker wears a white or black color.

**The one failure: long conversations.** Deep into a conversation it names an *earlier* subject, or a blend of
earlier ones:

> **you:** Where does a tiger live? **stream:** A cat lives in the water. *(the cat was two turns back)*
> **you:** What does a librarian do? **stream:** A tiger is a place where they help you…
> **you:** Can a duck swim? **stream:** Yes, a picror can swim!

Over 60 turns it stays steady at that level: 13–22% naming, 92% real words, no loops, every answer finished, never
a word out of turn. My reading: the copy path looks back through its notebook of recent letters for the subject,
and with no "Q:" or "A:" nothing marks where the newest question starts. H has those marks. The fix I would try
first: give each note in the notebook its age (how many ticks ago it was written), so the copy path can prefer the
newest message. It is one change, and I have not tried it.

**The warm start points the same way.** Started from the states training ended in, its notebook already holds an
earlier conversation. Timing and real words are as good as from cold, but naming drops: 29% of first answers
(67% cold) and 44% of follow-ups (71% cold). The more old conversation there is in the notebook, the more often it
picks an old subject.

**Try it yourself** (in this folder; each line you type reaches it at a typing rhythm, then it runs on its own,
tick by tick, until it has been quiet for a second; the state carries on from line to line):

```
& "$HOME\.venvs\hybrid-circuit-cpu\Scripts\python.exe" -I stream.py chat --seed 1 --run stream_shared --lanes shared --device cpu
```

What it did when I tried it, both the good and the fault in three lines:

> **you:** What does a dog eat? **stream:** A dog eats small insects like fruits, like water, and a black bear. *(220 ms)*
> **you:** Where does it live? **stream:** A dog lives in a field. *(220 ms)*
> **you:** Can a fish swim? **stream:** A dog can swim, but it needs to be stay healthy. *(340 ms)*

### So which method is better?

You asked to keep both and compare. My answer, with one seed of the stream method so far:

- **Turn-based is better at language today.** It names more subjects (87% against 67%) and holds a 12-turn
  conversation, where the stream drifts to earlier subjects. It also had three rounds of fixes; the stream has had
  one working run.
- **Streaming is better at being a live system,** and nothing in the turn-based version can do it. It decides for
  itself when you have finished, answers a third of a second later, waits through your pauses, stops by itself and
  stays silent for a minute when nothing happens. That is the behaviour your board needs: quiet below a threshold,
  act when there's something to act on.
- **Its remaining gap is one specific, nameable fault, not salad.** So I would make streaming the main method and
  keep turn-based H as the measuring stick: each stream result should be judged against what H does on the same
  text.

## 6. What I recommend next

Everything that talks tonight is a GRU standing in for the circuit. The circuit with the copy path (E) answers
single questions as well as the GRU did a day ago, but each of its updates is about 5× slower, so it gets a fraction
of the practice. In order:

1. **Make the circuit's step fast** (my pick for the most important next step). Compute the circuit's
   capacitor-and-conductance step in one fused piece of card code instead of many small ones. Until a circuit can
   practise as much as the GRU, every comparison between them measures patience, not ability. Then put circuit E
   into the stream setup that works tonight.
2. **One cheap stream run alongside: the notebook with ages.** Give each note its age, so the copy path can find
   the newest message; written down first, as one declared revision. It is a GRU run of about 75 minutes. If it
   fixes long conversations, the stream method passes everything, and the circuit gets a finished recipe to step
   into.
3. **Then eyes: your vision idea** (proposal_event_vision.md). The stream setup is exactly where a third lane
   belongs, "what changed on the screen this tick". Start on a made-up 64×64 screen and compare three inputs:
   - every pixel (your idea);
   - changes only (the event camera's way);
   - one full look, then changes.
   Measure it on finding the cursor and moving it onto a target. That is the start of mouse control with eyes open.

What I would not do yet: scale the network up, or add more conversation text. Tonight's failures were wiring
(padding, separate lanes, no notion of "newest"), not size, and fixing the wiring is cheap.

---

## 7. Later on 11 December (morning): the circuit practises properly, and the vision experiment

### 7.1 The circuit's step made fast (recommendation 1)

A circuit update is thousands of tiny calculations one after another, and the card spent most of its time
*starting* each one, not doing the arithmetic. Fix: record one stretch of the circuit's work as a CUDA graph and
replay it, so the thousands of starts become one.

It took three tries, all written down in `pass_marks_turns.txt`:

1. **One recording per whole update.** Ran out of card memory on its second recording.
2. **The same, with less memory kept for learning.** Recordings for a dozen batch lengths took 8 GB of the
   computer's own memory, and the run stalled.
3. **One 64-character piece, recorded once and replayed along the run** (working). Learning passes back from piece
   to piece. Checked in `probes_10_11_dec/piece_check.py`: the same loss to six decimals and the same gradients to
   one part in 100,000, using under 0.4 GB of the card.

### 7.2 Circuit E with the GRU's amount of practice (1–3 turn stage)

The recipe is H's: 1,750 updates of 1–3-turn runs from scratch.

| | M1 | M2 named / control | C1 | T1 follow-up named / control | S2 named in session / fresh | loops | S1 words / finished |
|---|---|---|---|---|---|---|---|
| **circuit E, now** | 98.9% ✔ | 77.4% / 0.0% ✔ | 94.2% ✔ | **52.1% / 0.4% ✔** | 31.9 / 80.6 = 40% ✘ | **5.7% ✔** | 91.5 / 98.4 ✔ |
| circuit E, overnight (262 updates) | 98.5% | 80.8% / 0.0% | 94.5% | 39.7% ✘ | 27% ✘ | 39.6% ✘ | 96.0 / 75.5 ✘ |
| GRU H at the same stage, seed 1 | 99.3% | 85.3% / 0.8% | 94.4% | 73.1% | 58% | 28.1% ✘ | 84.5 / 91.7 ✘ |

- **The circuit itself now carries a subject into a follow-up question.** It names the earlier subject in 52% of
  follow-ups, against 0.4% when the turn before was about something else.
- **It no longer falls into loops** in a 12-turn conversation: 40% loops before, 5.7% now. On that mark it is
  better than H was at the same stage.
- **One mark still fails:** in a long conversation it names the subject less often (40% of what it manages fresh;
  the mark is 50%). H also needed the 12-turn stage to pass this.
- **The 12-turn stage (350 updates, finished 12:46 pm) did not close the gap.** Follow-ups rose to 59% and session
  naming to 45% (the mark is 50%), so the circuit still fails that one mark, narrowly. By the rule written before
  it ran, seeds 2 and 3 were not run.
- **What its long conversation looks like.** Sentences start right and name the subject ("A cow makes a loud
  ...", "A pineapple ... a vegetable"), but the rest is often real words in no sensible order. From about the
  fourth turn it sometimes answers the *previous* question: "What does a librarian do?" → "A tiger lives in the
  ...". That is the same fault the stream GRU showed (an older subject beats the newest), so the next fix is the
  same for both: give each note in the notebook its age, so the copy path can prefer the newest question.

### 7.3 Vision: seeing a screen as a stream (your document, `vision.py`, `pass_marks_vision.txt`)

**The setup**
- A made-up 32×32 screen with grey windows, a cursor and occasional targets, in 20 ms ticks.
- Three ways of seeing it:
  - (a) every pixel every tick;
  - (b) changes only, as an event camera sends them;
  - (c) one full look at power-on, then changes.
- The same small network (a GRU) for all three. It must:
  - know where the cursor is;
  - move it onto a target within 2 s;
  - stay still otherwise.
- Every test starts from blank, and the network's own commands move the cursor.

**First run: everyone failed at reaching (19%, 42%, 26%).**
- The diagnosis (`probes_10_11_dec/vision_why.py`): on every missed target, the network never even started moving.
- In practice the teacher had moved the cursor, so the moving cursor was always on screen whenever the right
  answer was "move". The networks learned to say "move" when they see the cursor already moving.
- This is a known trap in learning by imitation. The fix is too: let the network drive during practice while the
  teacher still says what it should have done (called DAgger).

**After that one declared revision:**

| | cursor while moving (≤1 px) | cursor after it stops (≤1 px) | reaches target in 2 s (≥90%) | target already there at power-on | stays still (≥90%) |
|---|---|---|---|---|---|
| (a) every pixel | 5.9 px ✘ | 5.5 px ✘ | 19.8% ✘ | 3.8% ✘ | 65.7% ✘ |
| (b) changes only | 1.02 px ✘ (by 0.02) | 0.50 px ✔ | **99.5% ✔** | 0% ✘ | 98.6% ✔ |
| (c) one look, then changes | 0.88 px ✔ | 0.52 px ✔ | **98.7% ✔** | 0% ✘ | 92.8% ✔ |

The networks reach targets in a median of 0.44 s, as fast as the teacher, on nearly straight paths.

**What this says about your idea**
- **"Every pixel into one state" through a plain layer does not work.** A plain layer cannot find a 3×3 cursor
  among the windows. A raw picture needs a layer built for finding things in pictures (a convolution).
- **A stream of changes works.** It finds the cursor, remembers where it stopped, reaches targets as fast as the
  teacher, and stays quiet when nothing changes: the "quiet until there's something to act on" behaviour your
  board needs.
- **Its one blind spot is real.** Changes cannot show something that was already there and never moves. One plain
  look at power-on did not fix that, for the same reason (a).

**Three-seed check (finished 3:05 pm):** seeds 2 and 3 agree with seed 1 on every single mark.

| way of seeing | seed | V1 moving (≤1.0 px) | V1 after stop (≤1.0 px) | V2 hit in 2 s (≥90%) | V2 median / straightness | V2s at power-on (≥90%) | V3 quiet (≥90%) |
|---|---|---|---|---|---|---|---|
| (b) events | 1 | 1.018 ✘ | 0.500 ✔ | 99.48% ✔ | 440 ms / 0.989 | 0% ✘ | 98.59% ✔ |
| (b) events | 2 | 1.032 ✘ | 0.501 ✔ | 99.87% ✔ | 440 ms / 0.990 | 0% ✘ | 98.48% ✔ |
| (b) events | 3 | 1.033 ✘ | 0.503 ✔ | 99.61% ✔ | 440 ms / 0.988 | 0% ✘ | 98.69% ✔ |
| (c) look + events | 1 | 0.882 ✔ | 0.521 ✔ | 98.70% ✔ | 440 ms / 0.993 | 0% ✘ | 92.77% ✔ |
| (c) look + events | 2 | 0.953 ✔ | 0.547 ✔ | 99.35% ✔ | 440 ms / 0.992 | 0% ✘ | 95.51% ✔ |
| (c) look + events | 3 | 0.917 ✔ | 0.506 ✔ | 99.48% ✔ | 440 ms / 0.993 | 0% ✘ | 93.57% ✔ |

- **Marks passing at all three seeds:** `(b) events` passes 3 of 5 (`V1 after stop`, `V2`, `V3`) and misses `V1 moving`
  narrowly on every seed (1.018–1.033 px) plus `V2s` (0%). `(c) look + events` passes 4 of 5 (`V1 moving`,
  `V1 after stop`, `V2`, `V3`) and still fails `V2s` (0% on every seed).
- `(b) events` stays quieter across all three seeds (98.5–98.7% against 92.8–95.5%) and reaches 99.5–99.9% of
  targets (mean 99.65%), with median hit time 440 ms and 0.988–0.993 path straightness on every run.

Because all three seeds agree, the vision bench is ready for the next step: the same test with the circuit instead
of the GRU (`proposal_circuit_pointer.md`), and then one real input: the actual screen through `dxcam`, turned into
changes.

### 7.4 Proposals written today in a side chat (written up, not run)

You approved writing these up, not running them. Each states its own order (after circuit E's conversation result
and the vision rerun):

| file | what it proposes |
|---|---|
| `proposal_write_and_seal.md` | Memory that holds: hold switches started shut, switches that reach exactly zero, 1-bit latches, against a GRU ceiling, with tests at 10 s and 60 s; a cheap check of the stream fault (repeated notes outvoting new ones, against the newest note not being known); N1, a learned "write now" node; N2, a 4,096-note notebook; N3, a paged notebook with a map (from your "LLM in a Flash" idea) |
| `proposal_layered_circuit.md` | Arm L: circuit E in 4 layers, each node's step v' = a·v + b, so practice can work out all time steps at once (a parallel scan) |
| `proposal_rematch.md` | A fair rematch with H: the conversation circuits used one gate per node, where exp6 found two gates about 4× more efficient; arms E2, ES (a per-node speed switch) and E2S |
| `proposal_circuit_pointer.md` | The vision task with the circuit instead of the GRU (the "circuit follows" step), on event input with the GRU's DAgger recipe |
| `proposal_crossing.md` | Crossing from words to drawing: shapes learned by drawing, shape words learned from text, then requests pairing them in ways never practised |
| `proposal_timing.md` | The circuit on its own ground: irregular time (long pauses, different step rates, skipping silence), against H and H with an elapsed-time input |

The memory-manager idea (the circuit fetching what a large model needs next) is in `RESEARCH_AVENUES.md` as
entry 33, kept as an idea.

Two of these overlap with my recommendation. The stream-fault check in `proposal_write_and_seal.md` is the cheap
way to test "notes with their age" before training anything. And the rematch's two-gate finding should come
before any further circuit-versus-GRU comparison.
