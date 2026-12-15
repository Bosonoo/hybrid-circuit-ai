# The sessions behind the scores

[All visit outcomes](../../results/B1c/digest.txt) · [Typed memory exam](../../results/B1f/digest.txt)
· [Checker](../../full_visits.py) · [Objectives](../../../RESULTS.md#one-line-per-experiment)

## B1c. Reconstruct all 720 visits

The six models were each tested on 120 visits. The original
[B1c files](../../results/B1c/) give the prompts, settings,
summaries, and two worked examples per model. Here are all the
outputs. The [first twelve visits for C1](B1c/C1_000.json)
start at row 0 of the `cases` array of [C1's results](../../results/B1c/B1c_C1_result.json).
The next twelve start at row 12 in `C1_012.json`, and so on.
Each file uses the training seed and the first zero-based visit
index. Pair visit i with i + 60 for i from 0 to 59.

Each visit has ten ordered events. The first seven happened
before the application was closed and the last three after
reopening it. An event has a reply, a flag for the end of a
reply, start position and contact, every [x, y, move, down]
observation and the clicked control numbers. The drawing has
one more flag indicating whether further pen contact was
planned. The input scenes are small generated button layouts.
No real window captures or personal interactions are involved.

The public checker recomputes all the stored rows from 7,200
events and 691,200 action steps. It accepts recorded click
events and checks the geometry and required releases using
the same scoring code. It does not open a new window and test
the buttons anew. For a new local run, see [the candidate
instructions](../../CANDIDATE.md). The archived data includes
no stored models or future updates.

## B1f. Inspect 3,072 blind histories

Each of the [24 input groups](B1f/) has 128 histories of 30
messages. The first number in the file name gives the training
seed. The other three digits select the three wording switches.
Corresponding assignments and expected changes are in the
[original B1f files](../../results/B1f/). The script checks every
group against the digest registered before testing. These were
blind at scoring time. They are now public test inputs.

## Verify

From the round2 directory, run `python -I -B full_visits.py`
using the project Python environment. Running with `--compare`
also checks every source event, the input material for each of
the two processes and consistency with each model's identity.
`--export` creates the files from the private experiment archive
in a separate copy. The public and private checks both passed.
