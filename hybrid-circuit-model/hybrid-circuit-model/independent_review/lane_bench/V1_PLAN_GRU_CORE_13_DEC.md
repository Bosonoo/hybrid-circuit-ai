> **The other path, kept on purpose.** This is the v1 plan as it stood before the owner chose the circuit core, at 1:15 am Sydney on 14 December 2026 (the doc's revision 106). It follows the rule fixed on 12 December, which pointed to the GRU: the GRU converses better and trains for about a fifth of the cost. The chosen path is in `V1_PLAN_CIRCUIT_CORE_14_DEC.md`.

# v1 architecture and engineering plan

Dec 13, 2026 · @Kayne

## Summary

v1 is a desktop companion that chats, watches the screen, points, traces simple strokes, and learns from each day in a nightly sleep. It is two networks on one 20 ms clock, joined by a bus: a language core of 28M numbers and an eye and hand of about 4M.

**Decided tonight**

- **The language core is the time-aware GRU with the copy path (H-dt), not the circuit.** The circuit failed the conversation item of the rule fixed on 12 December, and it costs about five times as much to train.
- **The core has 28M numbers and learns at rate 0.0005.** F2b found it reaches 0.918 bits a character, against 1.001 for F2's 7.4M core.
- **The circuit stays as the hardware line.** Tonight it showed a real strength: it times pauses and delays that a GRU cannot (MT: 100% against 5-10%).

**Cost and time:** USD 100-155 of the USD 200, in six stages, each with a gate. About a week of training, then a week's trial on the laptop.

**Memory, tested tonight:** practising with names that never repeat lets it repeat a fact told just before 86-92% of the time (D3c). One night's sleep then keeps every fact for the next morning, corrections included (D4). Facts fade unless sleep replays them, so v1 saves every fact it is told in fact slots and replays them all each night.

**Weak spots:** facts from more than a turn or two back, and saying "I don't know" (near 0%); things already on screen when it wakes (28-59% found); dark mode (needs a new fovea); and shapes with several sharp turns. Talking and acting in one stream has never been run.

**Spent tonight:** about USD 62 on Modal. The month's bill stands at USD 144.62 after the credit, under the USD 200 limit, and every run has finished.

## What v1 will be able to do

After training, v1 should chat, keep the thread through a day, watch the screen, point, trace simple strokes and practise while alone. The table says how much each rests on.

**Tested** means passed its marks at toy size on three seeds. **Partly** means it works but misses a mark. **Designed** means built into the plan but never run.

| Ability | Evidence | Status |
| --- | --- | --- |
| Chats in simple English, naming the subject of a question | 86-88% at toy size (H) | Tested |
| Picks up a conversation after a long silence | Follow-ups after 30 minutes 79.5-80.3% (Y6t) | Tested |
| Copes with uneven typing | 87.5-89.1% once practised (Y2) | Partly: the practice cost 1-3 points elsewhere (Y2b failed) |
| Repeats a name it was just told | 86-92% just after, 48-52% two turns later, with fresh-value practice (D3c) | Partly: its reach is short, so fact slots come in |
| Says "I don't know" instead of inventing | 0-0.4% (D3) | Not yet |
| Remembers a told fact the next day, through sleep | 100% next morning, corrections too; unreplayed facts fell to 12.5-31% (D4) | Tested at toy size; must replay every fact nightly |
| Notices new things on screen and points at them | 93-98%, stopping within 0.7 px (Y8, V9r) | Tested on generated screens |
| Keeps still when nothing happens | 90.7-96% of quiet stretches (V9L) | Tested |
| Runs for hours without drifting | Four hours, no trend (V9L) | Tested |
| Finds what was already on screen when it wakes | 28-59% (V9f) | Partly |
| Works in dark mode | 0-0.4% with the present fovea (V11) | Designed: a new fovea |
| Traces a shape it is shown | Median coverage 0.78-0.80; lines, arcs, corners, rings traced (V10d) | Partly: squares, zigzags and triangles not yet |
| Knows how long a silence lasted | Reads elapsed time (H-dt) | Tested |
| Starts its own activity when alone, and reports it | Y7 | Designed |
| Talks and acts in one stream | F1 | Designed |
| Learns a new skill without losing old ones | Growth kept 99.2% of outputs; rehearsal kept old skills at 96% (V11) | Partly tested |
| Small sums | 15-69% at toy size (MT) | Weak |

## What v1 will not do

v1 is a companion with tens of millions of numbers, not an assistant with billions. These limits are deliberate for v1:

- **No general assistant work:** no code, no long essays, no broad world knowledge, no multi-step reasoning beyond everyday chat.
- **No reading through the eye:** its 32 x 32 sharp patch cannot read a page. Text reaches it only through the keyboard and its chat window.
- **No acting on the real computer by default:** its pointer is a virtual marker until the owner turns on the arm switch. It types into nothing but its own window, and has no internet.
- **No voice:** it hears and speaks in typed characters only.
- **No art style of its own yet:** it practises strokes and simple shapes. A style of its own is a goal for a later version.
- **No promise to remember everything:** a fact counts as kept only once sleep has consolidated it and the nightly check has passed. Until then it lives in the notebook, which a crash could lose.

## The whole system

```mermaid
flowchart LR
  KB["<b>Keyboard</b><br/>Each key, and when it was typed"] --> LANG
  SCREEN["<b>Screen</b><br/>screen_bridge.py, 50 frames a second, never saved"] --> EYE
  subgraph LAPTOP["Runs on the laptop (RTX 3070, 8 GB)"]
    direction TB
    LANG["<b>Language and memory core</b><br/>Event-driven GRU with a copy path (H-dt)<br/>Steps only when a character arrives<br/>Reads how long each silence lasted<br/>Notebook of recent notes and told facts<br/>Writes replies one character at a time"]
    BUS["Bus: requests go down, reports come up"]
    EYE["<b>Eye and hand core</b><br/>Whole-screen view plus a sharp 32 x 32 patch<br/>Where map, and a slot that holds the target<br/>Sees light and dark themes alike<br/>Controller moves the pointer smoothly<br/>Pen down and up for drawing strokes"]
    CYCLE["<b>Daily cycle, acting on both cores</b><br/>Awake: talks, points, draws. Alone: practises<br/>Asleep: learns the notes of the day<br/>A nightly check keeps or undoes the change"]
    LANG <--> BUS
    BUS <--> EYE
  end
  LANG --> CHAT["<b>Chat window</b><br/>Its typed replies"]
  EYE --> POINTER["<b>Pointer</b><br/>Virtual by default, real mouse if armed"]
  EYE --> PEN["<b>Pen</b><br/>Strokes on its canvas"]
```

*One 20 ms clock drives two cores joined by a bus. Every 20 ms the eye and hand step; the language core steps only when a character comes or goes.*

Both cores share one 20 ms clock. The eye and hand step every tick; the language core steps only when a character comes in or goes out, so a silence costs it nothing.

The bus carries requests such as "go to the target" from the language core to the eye and hand, and reports such as "done" back. Each core is trained on its own first and joined in Stage 4, so a fault in one cannot spoil the other's early training.

## The language and memory core

v1's language core is the time-aware GRU with the copy path (H-dt), grown to 28M numbers. The rule fixed on 12 December chose it over the circuit, and every result since points the same way except timing.

### GRU or circuit

| Evidence | GRU with copy path | Circuit, two gates a node |
| --- | --- | --- |
| Names the subject (M2), toy size, three seeds | 86-88% | 74-85% |
| Follow-up mark T1 | 78.6% (three-seed mean) | 56-65% |
| Held-out bits a character, toy size | 0.86-0.92 | 1.18-1.21 |
| A fact told just before (D3) | 59-72% | 38-42% |
| Training cost at about 27M numbers | About a fifth of the circuit's | About USD 12 a billion characters |
| One step at home, with CUDA graphs (L4) | Under 2 ms | 1.3-3.1 ms |
| Times a pause, from scratch (MT) | 5-10% | 100% |

### What it is

- **One GRU layer of 3,012 units**, reading and writing one character at a time. v1 widens the toy models' character set to every printable character, so the owner can type anything.
- **The copy path:** 32-wide keys and queries over the last 256 heard characters. It lets the core repeat a name exactly, which a GRU alone does badly.
- **Time:** the time since the last character is an input, and the core takes no steps in a silence (H-dt).
- **Fact slots,** because D3b showed that more practice makes told facts worse (Memory).
- **Learning rate 0.0005,** from F2b.

### Why 28M numbers

F2b settled the size tonight. Trained on the same 400M characters, a 28M one-layer GRU reached 0.918 bits a character at learning rate 0.0005, against 1.001 for F2's 7.4M one (trained at 0.002). At F2's learning rate of 0.002, the 28M GRU had under-trained (1.085). Two- and three-layer GRUs at 0.002 trained far worse (1.34 and 1.86); a lower rate for them was not tried.

28M numbers is 56 MB in bf16, easy on the laptop. A larger core would need more good text than Stage 1 has. Growth in the daily cycle can add capacity later.

### Where the circuit goes

- **The hardware line:** its non-negative conductances and capacitors map onto analog parts, which a GRU does not.
- **Timing:** MT found the one thing it does that a GRU cannot. A small circuit as a timing module on the bus is a candidate for v1.1.
- **The hand:** given the slot, the circuit learned to steer (from 4% of targets to 55%, C2c). Explicit memory parts let a loop-free circuit do jobs it could not, which matters for the hardware line; in v1, the GRU drives the hand.

## Memory: from a conversation to a permanent fact

v1 remembers at four time scales. The middle one, facts told in conversation, is the weakest today: tonight's D3 test failed every fact mark.

| Layer | What it holds | For how long | Status |
| --- | --- | --- | --- |
| Working state | The current topic and mood of the talk | Across silences of 30 minutes or more | Tested: follow-ups after 30 minutes 79.5-80.3% (Y6t) |
| Copy path and notebook | The exact recent words, so it can repeat a name | About 220 characters, a few turns | Tested; names are sometimes cut short |
| Fact slots | Told facts as key and value, newest value winning | Until the next sleep | Designed (Gemini's native memory); not yet on the GRU core |
| Weights, through sleep | Facts and corrections, kept for good | Permanent, if the nightly check passes | Tested at toy size (D4): 100% next morning, if replayed every night |

### What D3 found (13 December)

The GRU with the copy path practised told facts for 1,000 updates, three seeds. It learned them from nothing (0-2% before), and lost none of its old skills.

| Asked about a fact... | Named correctly | Mark |
| --- | --- | --- |
| Told just before | 59-72% | 85% |
| After one ordinary turn | 48-60% | 85% |
| After two | 25-31% | 85% |
| After a correction (the new value) | 48-67% | 90% |
| Never told: says "I don't know" | 0-0.4% (it invents a value instead) | 80% |

The circuit did worse on every fact mark (38-42% just after telling). Three faults show in the examples: names cut short ("Phoeb" for Phoebe), another fact's value given, and no "I don't know".

### What v1 does about it

- **More practice:** made it worse. D3b gave the same networks four times the practice, and facts told just before fell to 36-48%: the networks learned to answer from memory instead of copying. The fix was in the practice data (D3c): with values that never repeat, recall cannot work, and facts told just before rose to 86-92%, corrections to 79-89%, with old skills kept. Stage 2 practises this way.
- **Fact slots:** so v1's core gets Gemini's slots, as the rule fixed before D3b requires: a told fact is written as a key ("my dog's name") and a value ("Rex"). A question reads the slot by its key, and a key with no slot is the signal to say "I don't know".
- **Honesty first:** a companion that invents facts about its owner is worse than one that forgets. The Stage 2 gate includes "I don't know" at 80% or more when a fact was never told.
- **Sleep:** each night every known fact, newest value winning, becomes practice. In D4 every fact was named the next morning with an empty notebook; facts left out of the next night's practice fell to 12.5-31% (The daily cycle).

### Gemini's native memory so far

Gemini's design adds two parts to a core: crossbars that learn associations with a delta rule while it talks, and engram slots. On the circuit (M3 v2a, one seed) it names the subject 73.6% of the time, the same after silences of 60 s and 30 minutes (74.0% and 72.8%), and keeps 90% of that through 12-turn sessions. It missed the follow-up mark T1 (44.9%, mark 50%). Gemini's revised version (M3 v2c, finished tonight) passes T1 at 51.3% and names the subject 74.3%, the same after 30 minutes' silence. Through 60-turn talks it holds 57-62% without sliding, though from a lower start than the GRU.

## The eye

v1 notices what changes on the screen and moves its pointer there. Finding things that were already on screen when it wakes is its weak spot.

### How it sees

- **Periphery:** a coarse view of the whole screen that reacts to change: something appearing, moving or flashing. It sees the screen as it is, through `screen_bridge.py`, 50 times a second.
- **Fovea:** a sharp 32 x 32 patch that rides on the pointer. Where the pointer goes, the eye looks.
- **Where map and slot:** a small front end marks where something worth reaching is. A one-place memory (the slot) holds the target while the pointer travels.
- **Frame age:** an input that says how old the current frame is, so late or dropped frames do not throw it.
- **Controller:** a GRU of about 4M numbers drives the pointer. Given the slot, the circuit learned to steer, but reached 55% of new targets against the GRU's 93-98% (C2c), so the GRU keeps the job.

### What it can do (tested on generated screens)

| Skill | Result | Test |
| --- | --- | --- |
| Reach new targets | 93-96%, stopping within 0.45-0.56 px | Y8 |
| The same with frames late, dropped or at 12.5 a second | 95.5-98%, within 0.49-0.68 px | V9r |
| Four hours without a break | 92.6-97.3% in every 5-minute block, no drift | V9L |
| Keep still when nothing happens | 90.7-96% of quiet stretches | V9L |
| Find targets already on screen at wake-up | 28-59% with the slot (12-16% without) | V9f, V9g |
| Real screens at 50 frames a second | The eye fits the 20 ms tick 99.8% of the time | Gemini's SB2 |

### What changes for v1

- **Dark mode:** no fine-tuning taught the present eye dark screens (0-0.4%, V11). Its fovea measures light against a fixed grey, so v1 gets a fovea that ignores polarity, trained on light and dark themes from the start.
- **Forgetting:** new screen types are learned with half the practice on old ones (V11: the old skill held at 96%, against 0.4-7% without).
- **Its own gaze:** a gaze steered apart from the pointer did not learn (Y8e, Y8g). v1's gaze stays on the pointer.
- **Real screens:** before training ends, it is tested and briefly fine-tuned on frames recorded through `screen_bridge.py`. The frames are deleted after training.

It cannot read text: the sharp patch is 32 pixels wide.

## The hand and drawing

v1's hand moves the pointer smoothly to what the eye picks out. Its pen traces lines, arcs, corners and rings it is shown; shapes with several sharp turns are not learned yet.

### The hand

The controller sets the pointer's speed each tick, as in Y8, and stops within half a pixel of a target. A spring-driven hand was tried and rejected: it pointed as well, but moved 5-13 times more jerkily when its outputs were noisy. On the real screen, the hand moves a virtual marker unless the owner arms it.

### The pen

Drawing is taught as pointing with a pen: reach the start, press, follow a guide, lift at the end.

| Attempt | What changed | Result |
| --- | --- | --- |
| V10 | First strokes, from scratch | No stroke started: the start dot did not stand out |
| V10b | From the trained pointer | No stroke started: the dot was lost among the guide's own pixels |
| V10c | The start shown alone first, the guide once the pen is down | Strokes started 94-98% of the time. Straight lines traced fully, curves partly, closed shapes hardly (median coverage 0.40-0.46) |
| V10d | A "which way" front end that reads the guide's direction under the fovea | Median coverage doubled to 0.78-0.80, within 0.9 px of the guide; lines, arcs, corners and rings traced (83-100%); squares, zigzags and triangles 21-60% |

In V10c the pen also went down when it should not, in 30-41% of stretches with nothing to draw. With the front end it stays up in 97-99% of them (V10d), so the pen can go on v1's own canvas. Shapes with several sharp turns are the next step: practice that draws each turn as its own short stroke.

### What drawing means in v1

- **In v1:** tracing shapes it is shown, and practising strokes on its own canvas while alone.
- **Not in v1:** drawing from imagination, or a style of its own. The plan for v1.1 is to learn how people move a pen from Quick, Draw! strokes (CC BY 4.0), then to vary them in its own way.

## Time and numbers

v1 knows how long each silence lasted, and a timer lets it act after one. It will not be a calculator.

### Time

- **Silences:** the core reads the time since the last character when the next one arrives (H-dt's design). After a 60 s pause it names the subject 88-92% of the time, as with no pause. With turns 30 minutes apart it still follows up on the earlier subject 79.5-80.3% of the time (Y6t, 12 December).
- **Acting after a silence:** the core takes no steps while nothing happens, so the runtime wakes it with a timer, for example to start practising after 10 minutes alone.
- **The clock:** training gives it no sense of the date or the hour. The runtime will tell it, as a line it hears on waking and when asked ("It is 7:15 pm on Sunday"); Stage 2 teaches it to use that line. Designed, not yet tested.

### The circuit's sense of time (MT, 13 December)

The owner asked whether teaching maths and time shows an advantage. Tonight's test trained both kinds of network from scratch at 1.8M numbers, 4,000 updates, two seeds each. A silent tick carried no input at all.

| Task | GRU | Circuit |
| --- | --- | --- |
| How long was the pause (0.1-2 s) | 5-10% | **100%** |
| Say "!" after a set delay (0.2-1.8 s), to the tick | 22% (only the two shortest delays) | **78-100%** |
| Sums of 1-3 digits | 19-69% | 15-17% |
| Four-digit sums, never practised | 0% | 0% |

The circuit times pauses and delays from its own physics; the GRU never learned to count silent ticks. This is the first timing result the GRU cannot match. It does not change v1's core, which reads elapsed time as an input instead. It is the circuit's clearest strength, and a reason to keep it as the hardware line and a candidate timing module after v1.

### Numbers

Neither network is reliable at sums at this size: one GRU seed reached 69%, the other 19%. v1 gets templated sums in Stage 2, but answers to sums of more than two digits should not be trusted.

## Initiative and time alone

After a silence, v1 starts an activity of its own choosing and stops within a second when the owner comes back. This is designed but not yet tested (proposals Y7 and E3), so it is a training stage with its own marks.

- **When:** after a set time with no keystrokes and nothing new on screen (a setting; 10 minutes to start).
- **What to do, chosen by learning progress:** it prefers activities whose practice scores have been rising lately. It drops ones it cannot do at all, and ones it has mastered. This is the working form of "boredom".
- **Activities in v1:**
  - practise drawing a shape from its curriculum, on its own canvas;
  - look around the screen in view-only mode, or on practice screens;
  - rehearse the day's told facts (a small sleep, without changing weights);
  - sit quietly.
- **Telling the owner:** it keeps a short log, and its first reply when the owner returns mentions the latest activity ("I practised drawing circles while you were away").

| Mark (Y7) | Pass |
| --- | --- |
| Starts an activity within the set time of silence | At least 90% of silences |
| Stops within a second of the owner typing | At least 95% |
| Names what it did in its first reply | At least 80% |

Later, not in v1: reading approved web pages to learn things useful to the owner, and finding pictures to practise drawing from. Both need a text feed and an approved-sites list first; the 32 x 32 eye cannot read a page.

## The daily cycle

v1 lives each day in three modes: awake, alone and asleep. Only sleep changes its weights, and a nightly check can undo any change.

| Mode | When | What it does | What changes |
| --- | --- | --- | --- |
| Awake | The owner is typing or the screen is changing | Talks, points, draws when asked; writes what it is told into its notebook and engram slots | Its state and memory slots only |
| Alone | No keystrokes for a set time | Chooses its own activity (next section) and keeps a short log of it | Its state, slots and log |
| Asleep | Once a night, while the PC is idle | Turns the day's notes into practice and learns from it, with old skills rehearsed beside it | Its weights, if the nightly check passes |

### Sleep, step by step

1. Collect every fact it knows, from today's notebook and the saved fact slots, newest value winning, plus the scores of what it practised alone. Older facts are included, because a fact not practised again fades by the next night (D4).
2. Turn each fact into practice records: the fact asked in many different ways. With five ways in D4, a sixth way of asking found only half the facts.
3. Mix them half and half with rehearsal of old skills: conversation, the eye, drawing.
4. Train a few hundred updates on the laptop's card. On an L4, a card close to the laptop's, the GRU core's fact practice took 1.16 s an update (D3), so 300 updates take about 6 minutes there.
5. Run the regression suite: conversation marks, memory, eye and drawing benches.
6. Keep the new weights only if no mark fell by more than its tolerance. Otherwise restore yesterday's weights and keep the notes for another night.

### Why rehearsal is not optional

V11 (13 December) measured forgetting in the eye directly:

- **Without rehearsal**, plain fine-tuning on a new kind of screen wiped the old skill from 97% to 0.4-7%.
- **With half of the practice on the old screens**, the old skill held at 96%.
- **Protecting important weights** (each weight moves less the more it mattered before) kept 30-79%: useful where old practice data is scarce, but no substitute.

### Growing

When a skill stops improving over several nights, v1 adds capacity rather than squeezing more into the same nodes. The fixed-start growth check (\`b2\_fixed\_check.py\`) added 64 nodes to a trained circuit: 99.2% of its outputs stayed identical. With 1,000 updates of rehearsal, its typing then rose from 79% to 92% while it learned a new skill, steering a pointer (63% on target).

Sleep was tested tonight (D4, toy size, 12 owners). After one night, every told fact was named the next morning with an empty notebook, and every correction gave the new value; 100 updates were enough. But facts left out of the next night's practice fell to 12.5-31%. So each night replays every fact v1 knows, not only the day's.

## Training plan and budget

v1 trains in six stages on Modal for USD 100-155 of the USD 200, keeping the rest in reserve. Each stage must pass its gate before the next is paid for.

| Stage | What it trains | Data | Cards and time | Cost (USD) |
| --- | --- | --- | --- | --- |
| 0 Data | Nothing yet: downloads, licence checks, teacher conversations, a speed test of the full core at 28M | About 300M characters written by the teacher | 2-3 H100-hours | 10 |
| 1 Language | The language core alone: one-layer GRU, 28M numbers, learning rate from F2b | About 4B characters: TinyStories V1 and V2, teacher text | Two seeds side by side on one H100, about 4 hours | 15-20 |
| 2 Talk, memory, time | The copy path, notebook, time input and fact slots, with conversation, told facts, corrections, clock lines and uneven typing | Templates and teacher conversations | 3-6 H100-hours a seed, two seeds | 25-50 |
| 3 Eye and hand | Fovea for light and dark themes, where map and slot, controller, pen | Generated screens and strokes; a little recorded real screen | 15-30 L4-hours | 12-25 |
| 4 One stream | Both cores joined by the bus, in one endless stream of talk, screen activity and commands (F1) | Mixed streams | 6-10 H100-hours | 25-40 |
| 5 Daily cycle | Sleep, growth and time alone over simulated days (D4, E1, Y7) | Simulated days | 2-3 H100-hours | 10 |
| Reserve | Reruns, each stage's one declared fix, the circuit line |  |  | The rest: 45-100 |

### Where the numbers come from

- **Language:** a 28M GRU trained on 16,384 characters an update in 0.054 s, with two runs sharing one H100 (F2b). That is about 300,000 characters a second per run, or 4B characters in under 4 hours.
- **Talk and memory:** the copy path costs more than the GRU itself at toy size (0.7 s an update in D3). Its cost at 28M is not measured yet, hence the wide range and Stage 0's speed test.
- **Eye and hand:** tonight's eye and drawing runs took 1-2 L4-hours a seed a step, at USD 0.80 an hour.
- **Prices:** Modal's H100-class card at about USD 3.95 an hour, as in the cost bench.

### Order

Stages 1 and 3 do not depend on each other, so they run at the same time on different cards. Stage 2 needs Stage 1's core, Stage 4 needs both cores, and Stage 5 needs everything. With no failed gates, training takes about a week of evenings, then a week's trial on the laptop.

## Data and sources

v1 learns language from simple English and teacher-written conversation, and learns the screen and the pen from generated worlds. Only sources whose licences allow training are used. Gemini was asked to compile the full source list with sizes and licences (`V1_TRAINING_SOURCES.md`) but had not started by the end of the night. The sources below were checked tonight and are the starting list.

| Source | For | Size | Licence | Status |
| --- | --- | --- | --- | --- |
| TinyStories-train | Simple English, Stage 1 | 1.92 GB | CDLA-Sharing-1.0 | On the Modal volume (13 December) |
| TinyStoriesV2-GPT4-train | Better simple English, Stage 1 | 2.23 GB; it repeats V1's GPT-4 stories, so the two are deduplicated | CDLA-Sharing-1.0 | To download |
| The project's conversation text (`converse.py`, written by SmolLM2-360M-Instruct) | Turns, follow-ups, small talk | about 20 MB | Apache-2.0 teacher | In use since 10 December |
| New teacher-written conversations | The companion's voice, Stage 2 | 200-400 million characters | Teacher must be Apache-2.0 or similar (for example SmolLM2-1.7B-Instruct) | To generate (Stage 0) |
| Templated memory data (`d3_facts.py`) | Told facts, corrections, "I don't know" | Unlimited | Made here | Built 13 December |
| Templated time and number tasks (`mt_bench.py`) | Pauses, delays, sums | Unlimited | Made here | Built 13 December |
| Generated screens (the `vision_eye` worlds) | The eye and hand | Unlimited | Made here | In use; needs dark themes and more layouts |
| Generated strokes (`vision_draw_c.py`, `vision_draw_d.py`) | Drawing | Unlimited | Made here | In use |
| Quick, Draw! strokes | Human-like drawing, later | about 1 GB of simplified strokes | CC BY 4.0 | Later (v1.1), with the owner's OK |

Two ready-made conversation sets fit the companion's voice, both Apache-2.0, checked tonight:

- **Smol-SmolTalk** (Hugging Face): about 460,000 conversations, 1.9 GB, the set used to tune SmolLM2's smallest chat models. It also holds code and maths drills, which Stage 0 filters out.
- **Everyday conversations** (Hugging Face): 2,260 short chats about everyday topics, 5.7 MB. Too small to train on alone; it seeds the teacher's prompts instead.

### Teaching it from a small chat model

The owner asked whether a small instruction-tuned chat model could be distilled into v1. The practical way is to have the teacher write the conversations v1 learns from (sequence-level distillation), as `converse.py` already does at 20 MB:

1. Write prompts for the companion's persona and the topics it should know.
2. Generate on one H100-class card with vLLM. A model of about 1.7B numbers writes tens of thousands of word pieces a second there when many conversations run at once, so 300 million characters (about 75 million tokens) take roughly an hour, about USD 5.
3. Filter: drop answers with code, unsafe content or loops; keep those in the companion's voice.
4. Train Stage 2 on it, with the templated memory data mixed in.

Copying the teacher's word-by-word probabilities directly does not fit v1, which reads and writes single characters while the teacher uses word pieces, so it is left for later.

### Language through the eye

Also the owner's idea: letting v1 learn language by reading rendered text. The present eye cannot resolve letters, so this needs a reading mode first (a sharper patch moved along a line of text). It is a direction for v2, not part of v1's budget.

## Gates

Every choice in this plan follows marks written before the evidence came in. The v1 gate decides what v1 is built from. Stage gates decide whether each training stage has earned the next stage's money.

### The v1 gate

`proposal_before_v1.md` fixed this gate on 12 December, before any of its runs. v1's core is the circuit only if all six items pass, at toy size and on every seed. If item 1 or item 3 fails, the core is the GRU with the copy path.

| # | Item | Mark | Result | Status |
| --- | --- | --- | --- | --- |
| 1 | The circuit converses as well as the GRU (B1, G2) | Within 3 points of H's three-seed means: naming 87.0%, T1 78.6%, follow-ups 87% of fresh | L2, three seeds: naming 74-85%, T1 56-65% | **Fails** |
| 2 | A timing result the GRU cannot match (C1 R3 or R4, C3 TR2) | Any one passes, and the time-aware GRU does not match it | R3 passed, but H-dt matches it; R4 failed | Not met by the named tests. MT, a new test, found one: pauses timed 100% against 5-10% |
| 3 | The circuit points (C2 CP1) | 90% of targets reached within 2 s | C2: 39%. C2c, the circuit with an explicit target slot: 55%, stopping within 1.44 px | Fails (C2c's mark: 80%) |
| 4 | It scales no worse than the GRU (F2 SC2) | L2's gain from 2M to 28M numbers at least 80% of the GRU's | Circuit 1.209, 1.164, 1.152 bits at 2M, 7.4M, 28M; GRU 1.106, 1.001, 1.085. The 28M GRU under-trained at the shared learning rate, so the validity mark (SC0) failed; F2b then reached 0.918 | No verdict, by the run's own rule; the circuit's own gains flattened (0.012 bits from 7.4M to 28M) |
| 5 | The daily cycle works (D3, D4, E1) | FT1, FT2, FT4; SL1, SL2; W1 | D3: FT1, FT2, FT4 fail (D3c's practice fixes most of it). D4: SL1 and SL3 pass at 100%, SL2 fails on one seed, SL4' fails. E1 not run | Partly met: sleep works if every fact is replayed nightly. E1 becomes Stage 5 |
| 6 | One network, one stream, many skills (F1) | MS1-MS3 | Not run | Becomes Stage 4 |

**What the gate decides.** Item 1 has failed, so v1's language core is the event-driven GRU with the copy path (H-dt). Item 3 failed too (C2c). The circuit goes on as the hardware line.

One caveat: the rule says "after B2's best change is folded in". B2's receptor bank fixes inputs squeezed into few lanes, not one-hot characters. It has not been tried on conversation, and is not expected to close a 13-23 point gap on T1.

### Stage gates

Each training stage ends with a check. A failed check stops spending until the cause is found, with at most one declared fix per stage.

| After stage | Must pass before the next starts |
| --- | --- |
| 0 Data | Every source's licence recorded; teacher text filtered (no code, no loops); 1,000 random lines read and approved |
| 1 Language | Held-out bits per character on TinyStories-valid no worse than F2's curve predicts for the same size and text; no unrecovered loss spikes |
| 2 Conversation, memory, time | Every conversation mark the toy H-dt passes (M1, M2, C1, T1, S1, S2), within 3 points; D3's FT1, FT2 and FT4; naming after a 60 s pause within 3 points of no pause; uneven typing at least 75% |
| 3 Eye and hand | The toy eye's marks: Y8a, Y8b, Y8d and V9's V2 and V3 on fresh streams; dark-mode marks (V11's D1 and D3) with the polarity-free fovea; the drawing marks of V10 |
| 4 One stream (F1) | MS1: talking within 5 points while the eye runs; MS2: pointing within 3 points while it talks; MS3: "go to the target" done within 3 s at least 85% of the time |
| 5 Daily cycle (D4, E1) | SL1: the day's facts named next morning at least 80%; SL2: old skills within 3 points; SL3: corrections kept at least 80%; W1: each new skill within 5 points of its own day's score; and after five nights of replay, day 1's facts still named at least 70% |
| Ship | All of the above, then a week on the laptop with the nightly check passing every night |

## Engineering

v1 is one Python package. It is trained on Modal's H100-class cards and runs on the owner's laptop (RTX 3070, 8 GB) at 50 ticks a second. Every per-tick step is replayed from a recorded CUDA graph.

### Code

A new folder, `lane_bench/v1/`, imports the tested modules unchanged rather than copying them (`remember.py` and `timing.py` for the core, Gemini's `native_mem_lm_v2.py` for the fact slots, the `vision_eye*.py` family, `screen_bridge.py`). The seven fingerprinted files stay untouched.

| File | What it holds |
| --- | --- |
| `core_lang.py` | The language and memory core, behind one interface: `step(state, inputs)` for running, `seq_loss(batch)` for training |
| `core_eye.py` | The eye and hand: periphery, fovea, where map, slot, controller, pen |
| `bus.py` | The lanes between the two cores |
| `data/` | Stream builders: conversation, told facts, time, screen worlds, drawing |
| `train.py` | One stage from a config file: a Modal job, checkpoints, resume, evaluations |
| `evals.py` | Every pass mark as code: conversation, memory, eye, drawing, time |
| `runtime/` | The home loop: screen and keyboard in, chat window and pointer out, arm switch, log, sleep scheduler |

### Training jobs

- **Where:** Modal, on the image already used tonight (torch 2.15, CUDA 13.2). Data and checkpoints live on the `circuit-results` volume, never in the repository.
- **Resilience:** every job checkpoints every 2,000 updates and resumes from the last one. Modal restarted a container once on 13 December, so this is required, not optional.
- **Precision:** bf16 matmuls. On the circuit they cost +0.001 bits per character (`scaling_check.py`).
- **Records:** marks written before each run, three seeds for any decision, a digest and a README per run, as tonight.
- **Speed-up worth building for the circuit line:** in the circuit, 75% of a forward pass is elementwise work (gates, node update, scan), not matmuls. A fused kernel for those three would cut training cost two to three times.

### Runtime on the laptop

- **The tick:** every 20 ms the runtime reads the screen (`screen_bridge.py`, already tested at 50 Hz on this PC), steps the eye and hand, and steps the language core when a character arrives or while it speaks. A silent tick costs the language core nothing.
- **CUDA graphs:** on an L4, a card close to the laptop's, a GRU of 105M numbers stepped in 1.67 ms a character this way, and a 27M circuit in 1.3-3.1 ms, against 10-20 ms without graphs. v1's 28M GRU core is well inside the 20 ms tick. The eye's GRU already fits the tick 99.8% of the time (Gemini's SB2).
- **Memory:** a 27M core is 54 MB in bf16, the eye 16 MB. Both fit easily in 8 GB.
- **Persistence:** the state, the notebook and the engram slots are saved every minute and at shutdown, and restored at start-up.

### Safety and control

- The pointer is a **virtual marker** by default. The real mouse moves only while the owner's arm switch is on, and only over approved windows.
- **No network** by default, and no typing into other applications.
- **A full log** of everything it says and does, kept on the PC.
- **Screens are never saved:** `screen_bridge.py` saves no frames. The owner's told facts stay outside the repository, like the networks.
- **Rollback:** a nightly check runs before any change to the weights is kept. A failed check restores yesterday's weights.

## Risks and fallbacks

Each large risk has a test that catches it before most of the money is spent, and a fallback that still gives the owner a working companion.

| Risk | What catches it | Fallback |
| --- | --- | --- |
| The GRU core loses its toy-size skills when grown to 28M | Stage 2 gate: every toy mark within 3 points | More practice at the toy recipe's mix; failing that, a 7.4M core |
| Talking and acting in one stream interfere (never tested: F1) | Stage 4 marks | Keep the two cores apart, joined only by the bus |
| Sleep costs old skills (one seed of three in D4), or facts fade (D4: unless replayed) | Stage 5 marks; the nightly regression check | Replay every fact nightly from the saved fact slots; more rehearsal; weight protection; failing all that, answer from the saved slots alone |
| Real screens fool the eye: dark mode, faint buttons (Gemini's SB4; V11) | Real-screen tests through `screen_bridge.py` | A polarity-free fovea trained on light and dark themes from the start; a short fine-tune on recorded frames, deleted after training |
| Things already on screen at wake-up are still missed (30-63% found) | The wake-up bench | Accept for v1, or let the owner point things out; a better still-target front end in v1.1 |
| Training costs overrun (the copy path's cost at 28M is not yet measured) | Stage 0's speed test; each stage's budget line | Fewer seeds, shorter Stage 2, the 7.4M core; stage gates stop spending early |
| Data licences | Gemini's source list, licence per source | Only Apache-2.0, MIT, CC-BY or CDLA sources, and teacher models whose licences allow training on their outputs |
| Results tuned until they pass | Marks fixed before each run | One declared revision per experiment, three seeds before any decision |
| Acting on the real PC goes wrong | The arm switch and the log | Virtual marker only; approved windows only; nightly rollback |

## Evidence behind each decision

Every decision above traces to a run with marks written before it ran. Folders are under `lane_bench/results/`; pass marks sit beside the scripts.

### Talking and memory

| Run | What it found | What it decided |
| --- | --- | --- |
| Layered L2, three seeds (12 Dec) | The circuit passes every conversation mark, but names the subject 74-85% against the GRU's 86-88%, at 0.3 bits a character more | The v1 gate's item 1 fails: the core is the GRU |
| Y1, H-dt (12 Dec) | The time-aware GRU passes every mark H passes; 6-8 points behind H late in 60-turn talks | H-dt is the core |
| Y6t, a day of talk (12 Dec) | H-dt follows up after 30-minute gaps 79.5-80.3% of the time; H falls to 0-75% | Time since the last character is an input |
| Y2, uneven typing (12 Dec) | Practice fixes it (87.5-89.1%) but costs 1-3 points elsewhere | Uneven typing in Stage 2 practice, watched by the gate |
| Crowding probes (12 Dec) | Naming slides from 75-90% to 40-50% over long talks; old notes in the notebook cause it | v1's notebook lets old notes go |
| D3, told facts (13 Dec) | Facts named 59-72% just after telling, 25-31% two turns on; "I don't know" 0-0.4% | Told facts are v1's weakest skill; D3b and D4 follow |
| D3b, more practice | Four times the practice made facts worse (36-48%): the networks answered from memory. Practice with values that never repeat (D3c) lifted them to 86-92%, corrections to 79-89% | Fact slots are required; Stage 2 practises with fresh values |
| D4, sleep | Every told fact named next morning with an empty notebook (100%, 12 owners), corrections too, after as few as 100 updates; facts left out of the next night fell to 12.5-31% | Sleep goes into v1, replaying every known fact each night |
| M3 v2a, Gemini's native memory (13 Dec) | Naming 73.6%, unchanged after 30-minute silences; T1 44.9% (mark 50%) | Its fact slots are the candidate fix for told facts |

### Size, cost and time

| Run | What it found | What it decided |
| --- | --- | --- |
| Cost bench (13 Dec) | The circuit costs about USD 12 a billion characters at 27M, about 5 times a GRU | Budget; the GRU core is cheap to train |
| Step bench (13 Dec) | With CUDA graphs every candidate core steps in under 8 ms on an L4 | The laptop can run v1 at 50 ticks a second |
| F2, scaling (13 Dec) | Circuit 1.209, 1.164, 1.152 bits at 2M, 7.4M, 28M; GRU 1.106, 1.001, 1.085, the largest under-trained. No verdict on scaling; the circuit is behind at every size | The core stays the GRU; a circuit core would first need a learning-rate sweep at size |
| F2b, the GRU's shape (13 Dec) | 28M, one layer: 0.918 at learning rate 0.0005, 0.929 at 0.001; deeper GRUs trained badly at 0.002 | The core: one layer, 28M, learning rate 0.0005 |
| MT, maths and time (13 Dec) | The circuit times pauses (100%) and delays (78-100%); the GRU 5-10% and 22%. Sums: GRU 19-69%, circuit 15-17% | Timing is the circuit's strength; the circuit stays as the hardware line |

### Seeing, pointing and drawing

| Run | What it found | What it decided |
| --- | --- | --- |
| Y8, the moving eye (12 Dec) | 93-96% of targets reached, stopping within 0.45-0.56 px; a self-steered gaze failed | The eye rides on the pointer |
| V9r (13 Dec) | Late, dropped or slow frames: 95.5-98% | Frame age is an input |
| V9L (13 Dec) | Four hours without a break: 92.6-97.3% per 5-minute block | v1 can run all day |
| V9s to V9e (13 Dec) | Things already on screen at wake-up: 0-16% found | Still targets need a different front end |
| V9f, V9g (13 Dec) | A where map and slot: 28-59%; a reach reflex helped one seed of three | The slot is in; spotting the target is the bottleneck |
| V11, dark mode (13 Dec) | No fine-tuning taught dark screens; replay kept the old skill at 96% | A polarity-free fovea; rehearsal in every sleep |
| C2, C2b (12-13 Dec) | The circuit pointer reached 39%, then 3.5-5% of targets | The GRU drives the hand |
| C2c, circuit with the slot | With the slot the circuit learned to steer: 55% of new targets (from 3.6%), stopping within 1.44 px; mark 80% | The GRU drives v1's hand |
| Spring hand (12 Dec) | Points as well, but 5-13 times jerkier with noisy outputs | The hand sets speed, not a spring |
| V10 to V10c (13 Dec) | Staged strokes start 94-98% of the time; straight lines traced, curves partly | Drawing is staged: reach, press, trace |
| V10d, which way | Coverage doubled to 0.78-0.80, within 0.9 px; the pen stays up when it should 97-99% of the time; sharp-turn shapes 21-60% | The direction front end goes into v1's hand |
| Gemini's screen bridge (13 Dec) | Real screens at 50 frames a second; the eye fits the tick 99.8% of the time | `screen_bridge.py` is v1's eye on the real screen |
| Fixed-start growth (Gemini) | 64 nodes added, 99.2% of outputs unchanged; rehearsal kept old skills | Growth is part of the daily cycle |
