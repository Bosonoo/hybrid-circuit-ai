---
license: mit
language:
- en
library_name: pytorch
tags:
- from-scratch
- stateful
- recurrent
- character-level
- analog-circuit
- research
---

# hybrid-circuit-ai v1.1

One small network that holds a typed conversation, remembers what it is told, changes what it remembers when you
tell it to, says "I don't know." when it was not told, and draws simple line pictures as pen strokes, including
pictures it never practised.

It is a research model in a small made-up world. It is not a general chatbot.

- **What it is.** A simulated analogue circuit, trained from scratch: 5,009,543 trained numbers. No
  transformer and no pretrained parts.
- **One network, one state.** It reads one character a beat and types its reply one character a beat. What it
  remembers is held in its own voltages: 8,242 of them, most in 6,144 links that behave like memristors.
  Nothing is looked up outside the network.
- **What is new since v1.** A loop and a reset line inside the bank of links, and a wider text: four sizes of
  picture, a picture changed one word at a time, a picture said before it is drawn, and paths. v1 missed two of
  the eight lines of its bar. v1.1 holds every line on every copy, and draws pictures it never practised 94 to
  100 times in 100 where v1 drew them 0 to 53 times.
- **Three copies.** The same network was trained three times from different random starts (seeds 1, 2 and 3). All
  three are here, so that any result can be checked on each.

## A session

Typed to seed 1 from rest, through the project's chat script, on 16 December 2026:

```
you:     Hello.
circuit: Hello!
you:     My dog's name is Rex.
circuit: Okay, your dog's name is Rex.
you:     My picture is a small left square going right.
circuit: Okay, your picture is a small left square going right.
you:     The ball is under the left cup.
circuit: Okay, the ball is under the left cup.
you:     What is my dog's name?
circuit: Your dog's name is Rex.
you:     Draw my picture.
circuit: Your picture is a small left square going right: ruld: 666888444222
you:     Make it big.
circuit: Okay, your picture is a big left square going right.
you:     I swap the left cup and the right cup.
circuit: Okay.
you:     Draw my picture.
circuit: Your picture is a big left square going right: ruld: 666666888888444444222222
you:     Where is the ball?
circuit: The ball is under the right cup.
you:     Draw a small path going up, right, up, left.
circuit: urul: 888666888444
you:     Where do I live?
circuit: I don't know.
```

A drawing has three parts. Asked from memory, it first says the picture it holds. Then it says the drawing's
legs, a letter a leg: `r` right, `u` up, `l` left, `d` down. Then come the pen steps, one a beat: `6` right, `8`
up, `4` left, `2` down. The chat script shows the line the steps make.

## How to set it up and run it

You need Python 3 with PyTorch and NumPy. No graphics card is needed: on a processor alone a reply takes about a
second. Tested on 16 December 2026 with Python 3.13, PyTorch 2.15 and NumPy 2.5, from a fresh copy of the code
and an empty home folder.

**1. Get the code** (public, AGPL-3.0). Tested at commit `48fda5c` of branch `claude-v1-hand`.

```
git clone --branch claude-v1-hand https://github.com/Bosonoo/hybrid-circuit-ai
```

**2. Download this repository into a folder.** With the Hugging Face command line (`pip install huggingface_hub`):

```
hf download Bosonoo/hybrid-circuit-ai-v1.1 --local-dir v1_1_files
```

You can also download the files from the *Files* tab: keep `results` as a folder beside the `.pt` files and
`setup_v1_1.py`.

**3. Put the files in place.**

```
python v1_1_files/setup_v1_1.py --code hybrid-circuit-ai
```

It checks every file's sha256, then copies the networks to `~/Documents/data/talk_world/` and makes sure the three
result files and `world.txt` are in the code's `results/circuit_v1/run3/` folder. Those are the two places the
scripts look. `--check` only says what it would do.

**4. Talk to it.**

```
cd hybrid-circuit-ai/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench
python -I -B -u circuit_v1_chat.py --set run3 --arm CFB --seed 1 --rest
```

- `--seed 2` or `--seed 3` opens one of the other two copies.
- `--rest` starts from rest. Without it the chat carries on from the charges it saved after your last turn (a
  small file beside the network), so it still knows what you told it earlier in the session.
- While chatting: `/sheet` lists every kind of sentence it was taught, `/new` starts a new session, `/rest` puts
  every cell back to rest, `/quit` leaves.
- A few lines without the chat:

```
python -I -B -u circuit_v1_chat.py say "My picture is a tiny zigzag going down." "Make it go up." "Draw my picture." --set run3 --arm CFB --seed 1 --rest
```

End every line with its full stop or question mark, write numbers as words (it has no digits), and mind the
capital letters. The chat script works out the right reply by rule and tells you whether the circuit's was right.

**A new session forgets, on purpose.** In the text it learned from, nothing told in one session holds in the
next. A session ends at an empty line, which is what `/new` types. The network learned to clear its links there
by itself (see *What carries the memory*).

## What it was taught

Its whole world is the sentences below. `/sheet` in the chat gives the full list with every name and word.

| Thread | You can tell it | change it | and ask |
|---|---|---|---|
| Greetings | Hello. Good morning. Thank you. | | |
| Facts | My dog's name is Rex. I live in Tamworth. My favourite colour is blue. | No, my dog's name is Max. | What is my dog's name? Where do I live? |
| Cups | I put the ball under the left cup. | I swap the left cup and the right cup. | Where is the ball? |
| Rooms | Sam is in the kitchen. | Sam goes to the garden. | Where is Sam? |
| Counting | I have three apples. | I get two more apples. I lose one apple. | How many apples do I have? |
| The light | The light is on. | I press the switch. | Is the light on? |
| A picture | My picture is a small zigzag going left. | No, my picture is a big line going down. Make it big. Make it a zigzag. Make it go left. | What is my picture? How big is my picture? Which way does my picture go? Draw my picture. Draw a medium right hook going down. |
| A path | | | Draw a small path going up, right, up, left. |

A picture is one of four sizes, eight shapes and four directions: 128 pictures. A path is one to five legs, each
a quarter turn from the one before. A question about something it has not been told should get "I don't know."

## How well it does

The bar was written down before the run. Each line has to hold on every one of the three copies. A reply counts
as right only if every character is right, and a drawing only if every word, letter and pen step is. The test is
fresh sessions of 6 to 20 turns, made by rule and typed from rest: for each copy 8,890 questions about things
told, 2,979 about things not told, 1,779 drawings of pictures and 884 of paths.

| | seed 1 | seed 2 | seed 3 | the bar | |
|---|---|---|---|---|---|
| The test is sound: started from rest and carried on from practice, it scores the same (points apart) | 0.13 | 0.07 | 0.10 | within 10 | holds |
| Questions about things it was told | 94.09 | 92.05 | 92.92 | 75 | holds |
| The same, 11 turns or more later | 86.84 | 80.92 | 85.53 | 50 | holds |
| "I don't know." when it was not told | 99.90 | 99.90 | 99.97 | 90 | holds |
| Sessions of 30 to 48 turns, never practised | 85.08 | 82.09 | 83.81 | 60 | holds |
| Draws the picture named in the request | 99.53 | 100.00 | 100.00 | 90 | holds |
| Draws its picture again after a change | 99.78 | 93.06 | 100.00 | 90 | holds |
| Closed and opened again: the same replies | 11 of 11 | 11 of 11 | 11 of 11 | all | holds |

Figures are replies right in 100. Every line holds on all three copies, and so does the line that asks one and
the same network to clear all of them.

**Pictures it never practised.** Sixteen of the 128 pictures were held back from practice. v1's figures are for
the eight pictures held back from its own, smaller text, so the two rows are not the same test.

| | seed 1 | seed 2 | seed 3 | v1 |
|---|---|---|---|---|
| Held-back pictures, named in the request | 96.30 | 100.00 | 100.00 | 53.05, 15.49, 0.94 |
| Held-back pictures, from memory ("Draw my picture.") | 98.33 | 94.17 | 100.00 | 0.00, 14.88, 0.00 |
| Practised pictures, named in the request | 100.00 | 100.00 | 100.00 | 100.00, 100.00, 100.00 |
| Practised pictures, from memory | 100.00 | 93.50 | 100.00 | 97.17, 95.16, 93.27 |

In a separate look, each copy was asked once for every held-back picture and for a practised picture one word
away from it, by name and from memory: all 192 drawings were right.

**Paths.** A path is drawn from its legs alone, so it has no name to learn by heart.

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Practised paths | 99.86 | 99.46 | 100.00 |
| Practised legs at a size held back for them | 97.65 | 98.82 | 98.82 |
| Legs never practised at any size (60 requests) | 75.00 | 86.67 | 98.33 |

**By thread** (questions about things told):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Facts | 93.08 | 89.95 | 93.27 |
| Cups | 94.62 | 93.87 | 92.47 |
| Rooms | 92.36 | 91.94 | 92.36 |
| Counting | 88.99 | 85.54 | 84.43 |
| The light | 99.92 | 100.00 | 99.60 |
| The picture, asked in words | 100.00 | 95.67 | 100.00 |

**What carries the memory.** Each part was switched off in turn and the same test run again.

| Questions about things told | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| As trained | 94.09 | 92.05 | 92.92 |
| Every link put back to rest at the end of each line | 0.00 | 0.00 | 0.00 |
| The bank's outputs cut off | 0.00 | 0.00 | 0.00 |
| The loop cut | 60.70 | 54.45 | 50.66 |

| "I don't know." when it was not told | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| As trained | 99.90 | 99.90 | 99.97 |
| The reset line held shut | 23.60 | 16.78 | 17.93 |

What it knows of a session is in its links. It leans on the loop everywhere: with the loop cut, each of the six
threads falls by 25 to 51 points on the mean, the light and the picture most, and drawings from memory fall to
34.29, 3.42 and 26.07. That is a network trained with a loop and then tested without it. v1, which was trained
without one, shows what a network does that never had it. The reset line pulls fully at an empty line, where a new
session begins, and almost never at other line ends (a mean pull of 1.0 against 0.0079, 0.0 and 0.0). Held shut,
it still says "I don't know." in its first session, but in a later session, asked about a thing that an earlier
session told, it answers from that earlier session: on the three seeds it said "I don't know." there 1, 0 and 0
times in 46, against 46 in 46 as trained (`v1_1_reset_shut_look.py` in the code repository, 16 December 2026).

The full figures are in `results/digest.txt`. The bar and the notes written as the results came in are in the
code repository: `pass_marks_v1_run3.txt`, in the `lane_bench` folder.

## Technical summary

**The cell.** Every cell is a node of a conductance circuit. On each small step its voltage moves toward the
divider of the voltages its links join it to: `v <- a*v + (1 - a) * up / (up + dn)` with
`a = exp(-(up + dn) * dt / C)`, where `up` and `dn` are the summed conductances to the high and the low rail and
`C` is the cell's own trained capacitance (0.002 to 0.5). A link conducts through a gate that opens as its source
cell's voltage rises (or, for a second gate, as it falls). One character is one beat of 20 ms: four steps of 5 ms.

**The cascade.** 65 input lanes (one a symbol), four layers of 404 cells, and 65 output cells that give the next
character. Each layer reads the lanes and every layer below it:

| | reads | links (trained numbers) |
|---|---|---|
| Layer 1 | the lanes | 52,520 |
| Layer 2 | the lanes, layer 1 | 705,384 |
| Layer 3 | the lanes, layers 1 and 2, the bank's 96 outputs | 1,513,384 |
| Layer 4 | the lanes, layers 1 to 3, the bank | 2,166,248 |
| Output cells | the lanes, layers 1 to 4, the bank | 453,570 |

**The bank of links.** Between layers 2 and 3 sits a bank of 6,144 links: 4 heads, each with 64 key lines
crossing 24 value lines. On every beat, 48 sums of layers 1 and 2 and the character arriving drive the key lines,
the value lines and a write strength for each head. The links on the active key lines are read (96 outputs, which
layers 3 and 4 and the output cells read), and the links that were active on the beat before are pulled toward
what the value lines carry now. A link's voltage depends on what has passed through it, as a memristor's state
does.

**The loop** (new in v1.1). 48 loop cells inside the bank read the bank's outputs of the beat before, the same 48
sums and the character arriving, and add to the drives of the key lines, the value lines and the write strengths.
So what was read on one beat can decide what is looked up and written on the next: read, work out, write back.
It was built so that a thing the links hold can be changed by a rule: a swap of two cups, two more apples, a
press of the switch.

**The reset line** (new in v1.1). One line a head that pulls every link of that head toward rest. It can be
pulled only on a beat where a line ends, and how hard is trained.

**Where the 5,009,543 trained numbers are** (seed 1; the three copies have the same shape):

| part | numbers |
|---|---|
| Links between cells | 4,891,106 |
| Each cell's bias, leak and capacitance | 5,043 |
| Gates of the lanes and the cells | 6,594 |
| Gates that read the bank's outputs | 384 |
| Input lanes | 132 |
| The bank's own drives (key lines, value lines, write strength) | 78,920 |
| The loop | 27,168 |
| The reset line | 196 |

**The state** is 8,242 voltages and nothing else: 65 lane voltages, 1,616 cell voltages (four layers of 404), 65
output-cell voltages, 6,144 link voltages, the 256 key-line activities of the last beat and the bank's 96 outputs
of the last beat. Saving those numbers and loading them again carries a conversation on exactly: closed and
opened again in the middle of a session, each copy gave the same replies, 11 of 11.

**How fast the cells move.** On a 2,048-character session typed to seed 1, the middle effective time constant of
a cell-step is 76 ms in layer 1, 0.9 ms in layer 2, 11 ms in layer 3, 69 ms in layer 4 and 0.3 ms in the output
cells. In layer 1, 18% of cell-steps are slower than a second and 13% slower than ten seconds; in layers 2 to 4,
2 to 3% are slower than a second. A beat is 20 ms, so the cells alone hold little for long. The links do that.

**The practice.** Text made by rule (`desk_world4.py`): endless new sessions in the small world above. Nothing
was downloaded and no outside data was used. 56,000 updates of 64 readers by 256 characters, about 917 million
characters for each copy. The circuit's numbers start at a rate of 0.125, the bank's own at 0.00032 and the
loop's and the reset line's at 0.002, one cosine down to a tenth. The three seeds ran side by side on one RTX 5090
for 10.25 hours on 15 and 16 December 2026, using 7.72 GB of the card each. On the test's fresh sessions the text
costs it 0.1416, 0.1436 and 0.1424 bits a character (lower is better; v1 on its own text: 0.1481, 0.1477, 0.1488).

**Speed.** On two processor cores, seed 1 read 2,048 characters in 3.6 seconds.

## Limits

- **A small world.** It knows only the kinds of sentence above and a few dozen names, colours, foods, towns, rooms
  and things. Outside them it has nothing to go on, and it may answer wrongly instead of saying so.
- **Tested on its own kind of text.** Every test session is made by the same rules as the practice text, with
  other random draws. What practice never showed is the 16 held-back pictures, the sizes and legs held back for
  paths, and sessions of 30 to 48 turns. The figures say nothing about open conversation.
- **The text was not chosen blind.** Three texts were tried at a smaller size first, and the owner picked this one
  after seeing those results. The notes in the code repository say so.
- **One copy is weaker at long distances.** Asked to draw its picture 11 turns or more after it was told, seed 2
  is right 70.37 times in 100 where seeds 1 and 3 are right every time.
- **Memory.** It remembers inside a session. A new session starts empty, by its own reset. In the test, questions
  asked 11 turns or more after a thing was told are answered less often (the second line of the bar).
- **Pen steps only.** It has no eye and no smooth hand: a drawing is steps of one length in four directions.
- **Strict scoring.** One wrong character makes a reply wrong, so the figures are lower than a looser count would give.

## Who made it

The project and its ideas are Bosonoo's: the circuit, the links that remember, and the signal that goes round
and meets what arrives next. The v1.1 scripts (the loop and the reset line as built, the text, the practice run
and the tests) and this page were written by Claude (an AI assistant made by Anthropic) working for him.

## Files

| file | bytes | sha256 | what it is |
|---|---|---|---|
| `v1_run3_CFB_s1.pt` | 31,200,849 | `8d6ad016f4fcaaa8bfb9eab095c307b7de170de317ae25b0801f69658191a719` | the network, seed 1 |
| `v1_run3_CFB_s2.pt` | 31,200,849 | `aacb18021795e3ae2744eb420a0451d330db17ae0d2f7f148eae8f5c49ffbc9f` | the network, seed 2 |
| `v1_run3_CFB_s3.pt` | 31,200,849 | `8575640cb9eb96914624dbd7d8ac6ec7db13398ac6dbedf9bf5c70a4b9476d8b` | the network, seed 3 |
| `v1_run3_CFB_s1_state.pt` | 2,113,868 | `485a50c12686819f49661375cb88f361bda5940c260d27e52891f9198b289aad` | the charges of seed 1's 64 practice readers when practice ended (a record; no script reads it) |
| `v1_run3_CFB_s2_state.pt` | 2,113,868 | `82c7488f28b86af152240a80322e8159debf075987d2ded41e7fda2c79480c2b` | the same for seed 2 |
| `v1_run3_CFB_s3_state.pt` | 2,113,868 | `b1e13bd2bc22e7640aa9ee6b59c448932a356bdcf8d90015bfc36ce507bd3acc` | the same for seed 3 |
| `results/CFB_s1.json` | 45,450 | `9d294d15ca668fad58ebd4da412c3182c80db9d2ecc6e0f83acd53800f21108e` | seed 1's settings, practice log and test results (the scripts read it to open the network) |
| `results/CFB_s2.json` | 45,437 | `ae9e706840ee73ecc24a089f08d45fbb73c4436017c6b3aac890c8567e4345da` | the same for seed 2 |
| `results/CFB_s3.json` | 45,450 | `250915fe4a471c3cda0038e640b00aab63994dda1088105d7cb3eee57c927246` | the same for seed 3 |
| `results/world.txt` | 2 | `7de1555df0c2700329e815b93b32c571c3ea54dc967b89e81ab73b9972b72d1d` | which text the set was taught: picture world 4 (the scripts read it) |
| `results/digest.txt` | 11,963 | `b0be3886473ef832eec9cab673c534bb18d5f07c5565d1986b36b2606effb309` | the three runs' results side by side, and the bar |
| `results/heldback_look.json` | 65,935 | `23ef8227e0565f38e3d3924174f715468a405adebcbd79d03cf602b00268b002` | the look at each copy's drawings of its held-back pictures, reply by reply |
| `setup_v1_1.py` | 5,385 | `19e1c7ae8aa28d3d0d4cf6c3203930dd97c896ace6afd6ac769a6fd3dae3829e` | checks the files and puts them where the scripts look |

Every file above is also listed in `SHA256SUMS`.

## Licence

The files in this repository are under the MIT licence: the networks, the result files, the set-up script and
this page. The licence text is in `LICENSE`. The code that builds and runs the networks is in the code
repository and stays under that repository's licence, AGPL-3.0.
