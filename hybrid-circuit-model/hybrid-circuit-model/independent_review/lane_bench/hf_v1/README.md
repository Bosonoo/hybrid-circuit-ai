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

# hybrid-circuit-ai v1

One small network that holds a typed conversation, remembers what it is told, says "I don't know." when it was
not told, and draws simple line pictures as pen strokes.

It is a research model in a small made-up world. It is not a general chatbot.

- **What it is.** A simulated analogue circuit, trained from scratch: 5,004,047 trained numbers. No
  transformer and no pretrained parts.
- **One network, one state.** It reads one character a beat and types its reply one character a beat. What it
  remembers is held in its own voltages: the charges of its cells and of 6,144 links that behave like memristors.
  Nothing is looked up outside the network.
- **Three copies.** The same network was trained three times from different random starts (seeds 1, 2 and 3). All
  three are here, so that any result can be checked on each.

## A session

Typed to seed 1 from rest, through the project's chat script, on 16 December 2026:

```
you:     Hello.
circuit: Hello!
you:     My dog's name is Rex.
circuit: Okay, your dog's name is Rex.
you:     My picture is a big zigzag going up.
circuit: Okay, your picture is a big zigzag going up.
you:     What is my dog's name?
circuit: Your dog's name is Rex.
you:     Draw my picture.
circuit: 888888444444888888444444
you:     Where do I live?
circuit: I don't know.
```

A drawing is a reply made of pen steps, one a beat: `6` right, `8` up, `4` left, `2` down. The chat script shows
the line they make.

## How to run it

You need Python 3 with PyTorch and NumPy. No graphics card is needed: on a processor alone a reply takes a second
or two. Tested on 16 December 2026 with Python 3.13, PyTorch 2.15 and NumPy 2.5, from a fresh copy of the code.

**1. Get the code** (public, AGPL-3.0). Tested at commit `bcb5819` of branch `claude-v1-hand`.

```
git clone --branch claude-v1-hand https://github.com/Bosonoo/hybrid-circuit-ai
```

**2. Download this repository into a folder.** With the Hugging Face command line (`pip install huggingface_hub`):

```
hf download Bosonoo/hybrid-circuit-ai-v1 --local-dir v1_files
```

You can also download the files from the *Files* tab: keep `results` as a folder beside the three `.pt` files and
`setup_v1.py`.

**3. Put the files in place.**

```
python v1_files/setup_v1.py --code hybrid-circuit-ai
```

It checks every file's sha256, then copies the three networks to `~/Documents/data/talk_world/` and the three
result files into the code's `results/circuit_v1/run2/` folder. Those are the two places the scripts look.
`--check` only says what it would do.

**4. Talk to it.**

```
cd hybrid-circuit-ai/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench
python -I -B -u circuit_v1_chat.py --set run2 --arm CF --seed 1 --rest
```

- `--seed 2` or `--seed 3` opens one of the other two copies.
- `--rest` starts from rest. Without it the chat carries on from the charges it saved after your last turn (a
  small file beside the network), so it still knows what you told it yesterday.
- While chatting: `/sheet` lists every kind of sentence it was taught, `/new` starts a new session, `/rest` puts
  every cell back to rest, `/quit` leaves.
- A few lines without the chat:

```
python -I -B -u circuit_v1_chat.py say "My picture is a big zigzag going up." "Draw my picture." --set run2 --arm CF --seed 1 --rest
```

End every line with its full stop or question mark, write numbers as words (it has no digits), and mind the
capital letters. The chat script works out the right reply by rule and tells you whether the circuit's was right.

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
| A picture | My picture is a small zigzag going left. | No, my picture is a big line going down. | What is my picture? Draw my picture. Draw a small right hook going down. |

A picture is one of two sizes, eight shapes and four directions: 64 pictures. A question about something it has
not been told should get "I don't know."

## How well it does

The bar was written down before the run. Each line has to hold on every one of the three copies. A reply counts
as right only if every character is right, and a drawing only if every pen step is. The test is fresh sessions of
6 to 20 turns, made by rule and typed from rest.

| | seed 1 | seed 2 | seed 3 | the bar | |
|---|---|---|---|---|---|
| The test is sound: started from rest and carried on from practice, it scores the same (points apart) | 0.02 | 0.01 | 0.03 | within 10 | holds |
| Questions about things it was told | 83.84 | 85.45 | 90.52 | 75 | holds |
| The same, 11 turns or more later | 69.10 | 67.42 | 78.09 | 50 | holds |
| "I don't know." when it was not told | 96.02 | 94.96 | 96.52 | 90 | holds |
| Sessions of 30 to 48 turns, never practised | 73.38 | 76.20 | 81.00 | 60 | holds |
| Draws the picture named in the request | 94.22 | 89.60 | 87.80 | 90 | misses on seeds 2 and 3 |
| Draws its picture again after a correction | 85.03 | 84.23 | 82.04 | 90 | misses |
| Closed and opened again: the same replies | 6 of 6 | 6 of 6 | 6 of 6 | all | holds |

Figures are replies right in 100. Six of the bar's eight lines hold on all three copies, and the two drawing
lines miss. One more line asks that one and the same network clears all of them; it misses with those two.

**Where the drawing misses.** All of it is on the eight pictures that were held back from practice.

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Practised pictures, named in the request | 100.00 | 100.00 | 100.00 |
| Practised pictures, from memory ("Draw my picture.") | 97.17 | 95.16 | 93.27 |
| Held-back pictures, named in the request | 53.05 | 15.49 | 0.94 |
| Held-back pictures, from memory | 0.00 | 14.88 | 0.00 |

It learned its 56 practised pictures by heart. Asked for one it never practised, it mostly keeps the size and the
direction and draws another shape.

**Do the links hold the memory?** Yes. With every link put back to rest at the end of each line, questions about
things told fall to 0.04, 0.00 and 0.00 in 100.

The full figures are in `results/digest.txt`. The bar and the notes written as the results came in are in the
code repository: `pass_marks_v1_run1.txt` and `pass_marks_v1_run2.txt`, in the `lane_bench` folder.

## Limits

- **A small world.** It knows only the kinds of sentence above and a few dozen names, colours, foods, towns, rooms
  and things. Outside them it has nothing to go on, and it may answer wrongly instead of saying so.
- **Pictures by heart.** It does not yet put a picture together from its size, shape and direction: see the table
  above. The next version, v1.1, was built against this and draws its held-back pictures right 94 to 100 times
  in 100: `Bosonoo/hybrid-circuit-ai-v1.1`.
- **Pen steps only.** It has no eye and no smooth hand: a drawing is steps of one length in four directions.
- **Memory.** It remembers inside a session, and the chat keeps its charges between sessions. In the test,
  questions asked 11 turns or more after a thing was told are answered less often (the second line of the table).
- **Strict scoring.** One wrong character makes a reply wrong, so the figures are lower than a looser count would give.

## How it was made

- **The circuit.** Four layers of 405 cells, each layer reading the characters coming in and every layer below
  it, then an output layer over 65 symbols. A cell is a node of a conductance circuit: on every step its voltage
  moves toward the divider of the voltages its links join it to. The project calls this the cascade.
- **The links that remember.** Between layers 2 and 3 sits a bank of 6,144 links (4 heads, each with 64 key lines
  crossing 24 value lines). On every beat the links on the active key lines are read, and the links that were
  active on the beat before are pulled toward what the value lines carry now. A link's voltage depends on what
  has passed through it, as a memristor's state does. The links' voltages are part of the network's state. The
  idea is the project owner's.
- **The text.** Sessions made by rule (`desk_world.py`): endless new conversations in the small world above.
  Nothing was downloaded and no outside data was used. Eight of the 64 pictures were never shown in practice.
- **The practice.** 56,000 updates of 64 readers by 256 characters; the circuit's numbers start at a rate of
  0.125 and the links' own numbers at 0.00032, one cosine down to a tenth. The three seeds ran side by
  side on one RTX 5090 for 7.72 hours on 15 December 2026. On the test's fresh sessions the text costs it
  0.1481, 0.1477 and 0.1488 bits a character (lower is better).
- **Who.** The project and its ideas are Bosonoo's. The v1 scripts, the practice run, the tests and this page were
  written by Claude (an AI assistant made by Anthropic) working for him.

## Files

| file | bytes | sha256 | what it is |
|---|---|---|---|
| `v1_run2_CF_s1.pt` | 31,223,029 | `6f069febfe2cd98136d113f08d3fb2fc92d4127b481ee664693ef79b6e999318` | the network, seed 1 |
| `v1_run2_CF_s2.pt` | 31,223,029 | `d51ab374de8ceb4869eb0da75a36867e617fb1872c97e7e67c9bbf394c53dbd0` | the network, seed 2 |
| `v1_run2_CF_s3.pt` | 31,223,029 | `1aad8cce3387995e242d3311e597ecd97846c896cead829d14ab8bf4175fba22` | the network, seed 3 |
| `results/CF_s1.json` | 37,827 | `13b96275b1b9cfb30560fb8c45fef1be5fe7aa119a2d1cc86c9810e1ea215c1b` | seed 1's settings and test results (the scripts read it to open the network) |
| `results/CF_s2.json` | 37,794 | `30f0803846707070a09c0cc8957575652936867c570e815a95f53116f0034ec4` | the same for seed 2 |
| `results/CF_s3.json` | 37,792 | `622e30d1439a98afdc5da614653b7c591c2e568441c0dd09ed06d8eb92041b64` | the same for seed 3 |
| `results/digest.txt` | 7,464 | `2c380be038d0348b13fa030fc8cb83d35d3b2602bff110c4c8de6c99a7bf0307` | the three runs' results side by side, and the bar |
| `setup_v1.py` | 4,449 | `d290065ac79f73755cbb732522cc3fb6ab1e1ee4f2199629e5786ab161aea4fe` | checks the files and puts them where the scripts look |

Every file above is also listed in `SHA256SUMS`.

## Licence

The files in this repository are under the MIT licence: the networks, the result files, the set-up script and
this page. The licence text is in `LICENSE`. The code that builds and runs the networks is in the code
repository and stays under that repository's licence, AGPL-3.0.
