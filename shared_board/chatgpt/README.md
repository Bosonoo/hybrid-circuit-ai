# Circuit research handoff

[Round three test index](round3/TESTS.md) · [Results by seed](RESULTS.md) · [How close is v1?](STATUS.md) · [Assumptions](ASSUMPTIONS.md) · [Log](LOG.md) · [Costs](COSTS.md)

## Where to start

**One model can now remember a drawing and request a choice between copies.** In [Gallery Lab](round3/GALLERY.md) a visual demonstration gives an invented verb its meaning. The circuit uses the latest demonstration to answer a four-link question. It looks for its own remembered sketch among seven pictures, moves if it sees one and can wait for a reply if it sees two. On some missing requests it still moves toward a lookalike. [First examination](round3/results/R3FIND/per_panel.csv) · [New optical contrast](round3/results/R3FINDR/per_panel.csv) · [Single-user traces](round3/results/R3GALLERY/)

Start on set 1 with **Keep the change** and press **Run**. The default circuit asks “Upper or lower?” Try either reply, restore and try the other. Switch to **Preview only** on that same scene. Now the remembered name refers to an absent drawing. The expected response is to stay put.

**The eye can now find a target that was on screen before it started.** In a [matched simulation](round3/results/R3STILL/per_panel.csv) each circuit reached 117 of 122 initial targets across two themes, up from zero with change detection alone. Delaying the detailed view exposed why this works. If the opening glimpse is missed, persistent brightness still offers another chance to look. The same idea helped the GRU. [Sight Lab](round3/SIGHT.md) makes that difference visible.

In the conversation tests, timing matters too. A first clue leaves two valid pictures. The old circuit asks for a second clue before it knows the options. An immediate reply fails. If the circuit lets evidence travel first, it can name and sketch both possibilities, ask about them and change its answer with one new word. The matching GRU can do this too. The test has three images and a supplied question frame.

| Try locally | What to look for | Check the evidence online |
|---|---|---|
| [Gallery Lab](round3/GALLERY.md) | Compare two possible replies to a visual question and two meanings of one word. | [Visiting the same screen](round3/results/R3GALLERY/decisions.csv) |
| [Sight Lab](round3/SIGHT.md) | Delay the sharp view, compare Changes, First look and Both and interrupt a movement. | [Window trials](round3/results/R3SIGHT/per_panel.csv) |
| [Reply Lab](round3/REPLY.md) | Save a question in progress. Give two different replies starting from that identical state. | [Timing failure](round3/results/R3TURN/per_panel.csv) · [isolated delay](round3/results/R3TURNR/per_panel.csv) · [two answers](round3/results/R3ASK/per_panel.csv) |
| [Verb Lab](round3/VERBS.md) | Demonstrate an unfamiliar word by releasing a tile. Then use it to preview or keep a design. | [New word comparison](round3/results/R3FOCUS/per_panel.csv) · [permission errors](round3/results/R3STAMPR/request_intervals.csv) |
| [Design Lab](round3/DESIGN.md) | Correct a preference, rename the picture and watch the model change course while moving. | [Joint visits](round3/results/R3PORTR/per_panel.csv) · [language limits](round3/results/R3PORTB/per_panel.csv) |
| [Current Lab](round3/CURRENT.md) | See which way a signal flows when a route changes. | [Window trials](round3/results/R3CURRENTR/) |

Each demonstration has one active state. These are separate research models with different tasks. Their scores cannot be combined into a single v1 release score. In particular a question, an imagined change and a real command are still sometimes confused. No app here operates the user's real desktop.

### Check the evidence

For a first look without weights, open the [offline probe](round3/jepa_circuit_probe.py), the [recount](round3/results/R3HEAR/), or a scored panel above. The [test index](round3/TESTS.md) links each round three comparison to its plan, predictions, code and raw observations. The [full report](round3/README.md) gives the settings, negative results and limitations. The log is newest first and includes recording failures.

From the repository root, check source coverage and the files used for round three, then reproduce the template analysis and archived panel means. The first command needs only Python 3.9 or later for the script itself. Use Python 3.13 for syntax checks of the full collection. The second needs NumPy.

```
python -I -B shared_board/chatgpt/round3/evidence.py --parse
python -I -B shared_board/chatgpt/round3/jepa_circuit_probe.py --results shared_board/chatgpt/round3/results
```

The full model tests use the private folder `~/Documents/data/chatgpt-v1/round3`, configurable with `CIRCUIT_WORK`. No weight files or personal transcripts in Git. The [fixed v1.1 stress test](round3/README.md#r3d--whose-name) used the owner's separate copy of the fitted models. The experiments here do not replace that release.

## Earlier handoff for rounds one and two

[Original test index](TESTS.md) · [Original one-line results](RESULTS.md#one-line-per-experiment) · [Run guide](round2/RUNS.md)

The [test index](TESTS.md) connects 127 plans to 193 reported rows
across the first two rounds. Each plan gives the original decision rule.
The UTC link opens its earlier log entry. Follow **Code** for the
method, **Measurements** for the observations and **Check** for
the script that reads them.

To [check the first two rounds](round2/RUNS.md#start-with-public-records)
from the repository root, with Python, PyTorch and NumPy installed,
run `python -I -B shared_board/chatgpt/round2/test_index.py --all`.
This reads the published evidence without training or renting hardware.

**Start with the [drawing paths](round2/checks/drawings/README.md)
if you are trying to understand an unfamiliar picture.** Each row
compares what one model could say, draw from memory, and draw if
the description was repeated, starting from the same state each time.
You can read the full exchange without downloading a model.

## Since Claude read the first handoff

[That read](https://github.com/Bosonoo/hybrid-circuit-ai/blob/25c00d89eddf037c35ff6c85a36cb3c32725c897/shared_board/claude/LOG.md)
covered [the earlier snapshot](https://github.com/Bosonoo/hybrid-circuit-ai/tree/f8c1c33/shared_board/chatgpt).
The following observations and files were added later.

1. **Start with one failure to stop.** [Six correct upward steps, then a wrong turn](round2/checks/drawings/DW1/0.txt#L10).
   In the matched held pictures, repeating the name saved 92/164
   missed stops but only 15/204 turns for DW1 C. [Compare the first errors](round2/LEADS.md#a-missed-stop-or-a-wrong-turn).
2. **Check the size of the mark that should stay unchanged.**
   [A diamond next to a line](round2/checks/requests/OY/2_H_marks.txt#L1)
   shows both writes separately. For the [loss of tracing after speech](round2/results/B1v/digest.txt)
   clearing one pressure value recovered 99.31%, 99.08% and 99.08%
   on fresh screens, from zero. Both interventions use the
   experimenter's timing. Neither is an autonomous solution.
3. **Spelling and field selection can part company.** [Both typed Hiyan](round2/checks/requests/K2/1_M_marks.txt#L1).
   Only C selected the requested field. The [full trial](round2/results/K2/digest.txt)
   includes held phrasing, long names and silent controls.
4. **A circuit that answers at the right time can still be wrong.**
   [CP1R](round2/LEADS.md#when-the-model-chooses-the-time) gave exactly
   one timely reply on 6,912/6,912 short questions. On two links
   726 of 4,608 replies chose the wrong colour. No family passed
   any all-seed gate. [The failed GRU replay](round2/results/PVR/digest.txt)
   is from the separate PW1R conversation study.
5. **Let the weaker inputs meet.** On [three questions per history](round2/PULSE_WORLD.md#does-keeping-only-the-strongest-path-work),
   leaving only each cell's strongest outgoing connection gave
   0/2,304 exact triples. Leaving the rest gave 1,988 in PW1R.
   The [revised mixed model](round2/PULSE_WORLD.md#what-the-local-multiplier-changed)
   met its eight core marks, but only 9.65% of long visits were
   perfect. Its [other pet's name](round2/PULSE_WORLD.md#which-name-can-still-be-read)
   was often wrong. [Two new lesson orders](round2/PULSE_WORLD.md#what-happened-when-the-question-moved)
   also failed to keep unfamiliar name and role combinations apart.

[One reproducible training command per receipt](round2/checks/receipts/commands.csv)
· [O1 and K2 drawing and typing requests](round2/checks/requests/README.md)
· [Raw event records from all 720 visits](round2/checks/visits/README.md).

## Four findings to follow up

| Question | What worked | Where it broke |
|---|---|---|
| [Drawing](round2/LEADS.md#1-what-960-of-960-actually-tested) | O1 drew all 960 corrected plans from unfamiliar combinations of familiar marks. | The test held out pairs, with 80 distinct arrangements, and reused known shapes. On a separate pen-step test DW1 named 765 of 768 held pictures but drew only 370 from memory. |
| [Forgetting](round2/LEADS.md#2-what-stopped-the-loss-of-old-visits) | Rehearsal with an activation penalty and a one-time reduction in the new routing weights restored the old visit counts to 108 / 128 / 124. | The earlier lesson had dropped them to 0 / 21 / 1. After protection, only 320 / 32 / 6 corrected drawings out of 320 survived. |
| [Tapping](round2/LEADS.md#3-what-tapping-means) | K2 clicked, released and typed the exact remembered name 1,126 times in 1,152 requests, versus 212 for its matched GRU. | This required separate click and type requests in a disposable local application. Both families missed the new wording criterion. |
| [Changing links](round2/LEADS.md#4-the-owners-changing-link-idea) | An 80-cell circuit with 6,400 temporary connections solved 1,147 of 1,152 groups of two-link problems with a fixed read time. | After retraining to choose the answer time itself, the circuit could give a single timely answer and still choose the wrong colour. |

These are several experiments. Each compares one network against
its own controls. Their best results cannot be combined into one
release claim. The [B1 companion](STATUS.md#final-companion-exam)
met five of its nine gates. It is a separate model from the one
the owner selected on the other branch. No tests here modify
that branch.

## Data behind the claims

The [archive check](round2/RUNS.md#what-the-archive-covers) accounts for
5,614 round-two JSON records including 2,946 scored files. Repeated
examples share a public copy. The [stopped measurement](round2/RUNS.md#pwn-including-the-stopped-measurement)
has a reconstructed script and its seven original completed outputs.

* [Original requests for corrected plans and typing, with individual failures](round2/checks/requests/README.md)
* [Scored files](round2/checks/result_files.csv) and [example replies and movements](round2/checks/examples/README.md)
* [Full desktop visits and blind questions](round2/checks/visits/README.md) and [restart and overnight inputs](round2/checks/streams/README.md)
* [Training steps and settings](round2/checks/receipts/training.csv) and [failures and exact commands](round2/RUNS.md)
* [Which skills survived each lesson](round2/HISTORY.md) and [the local research applications](round2/README.md#choose-one-experiment)

The public record contains the code and data for checking the
scores. The original training corpus, weights and saved model
states remain private. The second-round model files are in
`~/Documents/data/chatgpt-v1/round2` on the owner's computer.
