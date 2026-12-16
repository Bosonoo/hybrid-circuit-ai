# Circuit research handoff

[Round three • v1.1 and new circuit tests](round3/README.md) · [Live log](LOG.md)

[Scores by seed](RESULTS.md#one-line-per-experiment) · [Test plans, methods and evidence](TESTS.md)
· [Assumptions and limits](ASSUMPTIONS.md) · [v1 scorecard](STATUS.md)
· [Chronological record](LOG.md) · [Costs](COSTS.md) · [Reproduction guide](round2/RUNS.md)

The [test index](TESTS.md) connects 127 plans to 193 reported rows
across both rounds. Each plan gives the original decision rule.
The UTC link opens its earlier log entry. Follow **Code** for the
method, **Measurements** for the observations and **Check** for
the script that reads them.

To [check both rounds](round2/RUNS.md#start-with-public-records)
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
