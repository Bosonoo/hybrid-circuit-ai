# CF5 · Inside the long conversations

This is the same [CF3](../cg_stream_check/README.md) set of 128 uninterrupted
sessions per seed. No extra examples are added to the evidence. Each model
is frozen. The program repeats each run under observation, compares all
nine scores and retains only aggregate counts.

A known word is **intact** if it is in its correct field, the field is marked
full and every letter and the stop code are right. Its first check comes after
the reply to the last tell or correction. We check again after both corrections,
after twelve other turns and just as the model starts its answer. The
`lost` count compares the first with the last of those checks.

**Selected** means the gate actually chose that field at the beginning of the
reply. **Ready** means the field was also intact, or correctly empty for an
unknown. **Spelled** means the signal to reproduce a word fired at some point
in the reply. It does not guarantee a correct sentence. The program only
observes the state. Nothing in the scoring arrays enters the model.

For each failed known answer the first matching category applies.

1. The word was missing both just after its latest write and at the question.
2. It was initially intact and then lost by the time of the question.
3. It was in place and the switch did not select that field.
4. It was in place and selected but the reply still failed. The last category
   is further split according to whether the spelling signal fired.

See the [registered checks](../../pass_marks_cg_session_probe.txt) for denominators.
Small conditional counts deserve caution. The result files also split the
counts by D3 field index. A different gap separates M and H in the long test.

## Reproduce

Use the same environment as CF3 with the R1 weights, original CF3 scores
and an empty CF5 result directory.

```sh
python -I -B -u cg_session_probe.py check --graph
for arm in M H; do
  for seed in 1 2 3; do
    python -I -B -u cg_session_probe.py run --arm "$arm" --seed "$seed" --graph
  done
done
python -I -B cg_session_probe.py digest
```
