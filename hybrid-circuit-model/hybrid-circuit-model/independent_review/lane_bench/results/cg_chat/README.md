# Try one circuit locally

On the project laptop, open `cg_chat.cmd` from `lane_bench` to load the first
M3 v2c circuit trained on fresh values. It uses the existing Python environment
and loads just one model. For the revised version open `cg_chat_r1.cmd` directly or run `cg_chat.cmd --variant r1`.
Use `--seed 2` or `--seed 3` to inspect the other runs. No model is selected
based on a good example.

The terminal uses the same character stream as the tests. It measures the
pause since the previous reply. Type `/new` to clear the state, `/restart`
to preserve only memory cells or `/quit` to exit. Closing the program discards
the session. This is a small experimental text model. Use made-up examples
and expect mistakes, especially on unfamiliar wording.

For example, try these messages in order.

1. My dog's name is Rex.
2. What is my dog's name?
3. No, my dog's name is Max.
4. /restart
5. What is my dog's name?
6. What is my cat's name?

The app does not rent a GPU or send your input to a service. It does not see
your screen, operate a mouse or store a transcript. The demo checks familiar
wording only. For measured results see [the held-out fact test](../cg_native_facts/README.md)
and [the uninterrupted session](../cg_stream_check/README.md).

## Python interface

Use the original Python environment with PyTorch and NumPy. The default data
directory is `~/Documents/data`, configurable with `TALK_DATA`. The corpus
`converse/qa.txt` rebuilds the training vocabulary. Under `chatgpt-v1/` the
experiment writes `cf1_M_fresh_s1.pt` and, for the revision, `cf1r_M_s1.pt`,
with corresponding files for seeds 2 and 3. The weights are not part of Git.

```sh
python -I -B -u cg_chat.py chat --variant fresh --seed 1
python -I -B -u cg_chat.py demo --variant r1 --seed 1
python -I -B -u cg_chat.py check --variant fresh
python -I -B -u cg_chat.py check --variant r1
```

`demo` runs the four-prompt example. `check` scores that example on all three
seeds and verifies the restart and clear operations. Use `--no-graph` to
disable CUDA replay. The CPU path is slower and can sample different answers.
