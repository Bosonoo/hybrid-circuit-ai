# CF4 · Find the step that loses a familiar fact

[The R1 wording test](../cg_hold_revision/README.md) asks once with a
familiar question and once with a different wording, each with the same
512 synthetic examples per seed. This diagnostic inspects those same
examples again. It uses frozen weights and records counts only.

The inspection checks the target field and the exact encoded word, including
its stop marker, twice. The first check follows the model's acknowledgement.
The second comes just before its answer to the question. At that point the
read decision has already happened. A missing selection means the switch
stayed closed. A wrong selection means it opened a different field.

For each inexact sentence the counts use the first applicable category.

1. The intended word is missing or changed.
2. The word is intact but the correct field was not selected.
3. Both were right and the reply still differed from the reference.

This breakdown identifies where to look next. An alternative way to phrase
a correct reply also counts as an inexact sentence. The value score handles
that separately. `ready` means both the right word and the right selection
were present. Counts in `fields` use D3's field order, from dog through town.

The two input checks zero out the contribution from the shared layer or from
the recent characters to **one linear decision**. The program reads the scores
without sending those decisions into the model. If a read still works without
a feature group, that alone says nothing about how the circuit would write
the word, generate a sentence or behave if trained without those features.

## Reproduce

Use the same machine, software, R1 snapshots, earlier R1 result JSON and
training vocabulary as before. Use a fresh output directory. For each seed
the program checks whether the original wording counts came back exactly.

```sh
python -I -B -u cg_route_probe.py check --graph --gpu-mem-gb 4.8
for arm in M H; do
  for seed in 1 2 3; do
    python -I -B -u cg_route_probe.py run --arm "$arm" --seed "$seed" --graph --gpu-mem-gb 4.8
  done
done
python -I -B cg_route_probe.py digest
```

See [the registered interpretation](../../pass_marks_cg_route_probe.txt).
No model changes, new training data, inference hints or new equipment.
