# CF3 · How much stays right in a continuous conversation?

This is an evaluation, with no new training. It uses the existing small
checkpoints. No conclusion about the larger proposed v1 size follows directly.

**Conversation.** Use the M3 v2c new-pairing, subject, word, follow-up and
session tests with the same random seed and temperature. Repeat twelve
questions five times in one state. Also compare naming with a minute between
question and answer against the same queries and sampling seed with no gap.

**Mixed session.** Each of 128 simulated owners tells the model six different
facts. Three are real held-out words and three are invented words. They correct
two of the six, with unrelated turns in between. After a further twelve
ordinary questions, ask about all eight fields, including two never supplied,
in random order. The model hears only its own replies. There is no teacher
answer, saved history or state reset between turns. M gets a simulated minute
before the final questions. H gets the usual second. Compare a model with its
own earlier version in this test. The separate gap test uses the same minute
for both.

A fully correct session requires all six newest values, neither stale value
on its corresponding correction, and two correct abstentions. It uses D3's
whole-word and abstention tests. Exact answers and exact sessions require the
full reference wording as well.

Use the [CF1](../cg_native_facts/README.md) environment and snapshots. For a
fresh variant the script uses the original model directly. For a revised
variant it loads one complete R1 state dict.

```sh
python -I -B -u cg_stream_check.py check --graph
for variant in fresh r1; do
  for arm in M H; do
    for seed in 1 2 3; do
      python -I -B -u cg_stream_check.py run --variant "$variant" --arm "$arm" --seed "$seed" --graph
    done
  done
done
python -I -B cg_stream_check.py digest
```

Use a clean result directory before training or evaluating. Scoring refuses
to replace an existing result. See `../../pass_marks_cg_stream_check.txt`.
