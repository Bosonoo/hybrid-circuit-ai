# CF1 · Told facts in one circuit

The question is whether the existing M3 v2c circuit can use a newly supplied
value, replace it after a correction, preserve a different value, and decline
an unknown question. This experiment uses synthetic conversations. It gives
no model access to a desktop or personal messages.

## Reproduce

Use the external data that produced the original turns12 checkpoints. Set
`TALK_DATA` to the directory holding `converse/qa.txt`, `converse/test.json`
and all six starting snapshots under `answer/remember/`. Their file names are
`native_hybrid_v2c_turns12_s{1,2,3}.pt` and `remember_turns12_H_s{1,2,3}.pt`.
Weights stay under `$TALK_DATA/chatgpt-v1/`. Start in a clean copy of the
registration branch with the runner scripts and **without** saved result JSON
or partial optimizer states. The commands resume from existing files.

From `lane_bench/`, with Python, PyTorch and NumPy installed, run the following.
The rented GPUs were A100 SXM4 80 GB, PyTorch 2.9.1+cu128 and NumPy 2.3.4.
We used one CPU thread per task. Each command below uses one GPU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_BLOCKTIME=0 OPENBLAS_NUM_THREADS=1
python -I -B -u cg_native_facts.py check --gpu-mem-gb 65 --chunk 64 --h-chunk 128 --no-recompute
python -I -B -u cg_native_sleep.py check --gpu-mem-gb 65 --chunk 64 --h-chunk 128 --no-recompute
for arm in M H; do
  for seed in 1 2 3; do
    python -I -B -u cg_native_facts.py run --arm "$arm" --seed "$seed" --gpu-mem-gb 70 --chunk 48 --h-chunk 128 --no-recompute
    python -I -B -u cg_native_sleep.py run --arm "$arm" --seed "$seed" --gpu-mem-gb 70 --chunk 48 --h-chunk 128 --no-recompute
  done
done
python -I -B cg_native_facts.py digest
python -I -B cg_native_sleep.py digest
```

The original run scheduled independent seeds across cards. On a laptop with
8 GB, leave recomputation enabled, use `--chunk 8 --h-chunk 16 --gpu-mem-gb 4.8`
and run one task at a time. Changes of device or chunking can affect training.
The original private weights and synthetic corpus are required for training.
Rebuilding the digests from complete saved results does not require them.

## Interpretation

- `M` is the trained four-layer circuit with its native memory. `H` is a separate
  GRU with a 256-note copy mechanism, used only for comparison.
- All answers are generated one character at a time at temperature 0.5.
  Rehearsal and evaluation use the original D3 functions and the same cases.
  Seventy percent of fresh-arm practice values are newly sampled syllable
  strings. Repeat draws are possible. The fixed arm draws from the usual pools.
- The scores check for a whole-word mention, not a perfectly worded reply.
  The invented-answer score searches for the requested answer stem. It can
  miss other kinds of unsupported statements. Compare it with the direct
  abstention score and the rate of naming a value belonging to another fact.
- A memory-only restart restores just the internal memory tensors listed in
  `pass_marks_cg_native_facts.txt` for M and the usual notebook for H.
  The full wipe discards both. The restart mark is relative and may pass even
  when the model remembers almost nothing.
- See [CF2](../cg_native_sleep/README.md) for a separate, supervised overnight
  test. The real-time and overnight tests answer different questions.
