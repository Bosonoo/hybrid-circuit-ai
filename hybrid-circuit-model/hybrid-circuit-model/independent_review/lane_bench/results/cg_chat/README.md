# Try one circuit locally

## Open the window

On the project laptop, double-click [cg_view.cmd](../../cg_view.cmd).
It starts one revised M3 v2c model, always seed 1 unless you specify
`--seed 2` or `--seed 3`. Wait for **Ready**. The example buttons fill in
a message. Press Enter or **Send** to send it. You can also type directly.

Try **Tell**, **Ask**, **Correct**, **Ask**, then **Rephrase**.
The right side shows what was actually written to each of the eight
single-word fields. Each can hold up to 16 letters. The highlighted field
is the one the circuit selected at the start of its reply. A dash in
**Last read** means there was no selection. **Spelling** shows whether
the signal to reproduce a stored word fired during the reply.

If a word is still shown but **Last read** is blank, the question failed
to select any field. If the correct field was selected and **Spelling**
says **Did not fire**, the word did not get the extra push into the reply.
The original language circuit can sometimes supply the word on its own.
An empty field should stay silent while the circuit declines the question.

**Reset, keep memory** keeps only the declared memory cells and resets
the rest of the model. **Clear all** also clears the words, conversation
and draft. Closing the window ends the session. The panel decodes the
model's voltage codes for display. No panel value or text history goes back
into the circuit. The model hears the characters you send and what it says.

The test ran on the project's Windows laptop with Python, Tk 8.6 and PyTorch.
The window targets 840 × 570 or larger at 100% display scaling. For a
different installation, use the environment and data described below and run
`python -I -B cg_view.py`. The Windows launchers use the existing environment
under `~/.venvs/hybrid-circuit-gpu`. No installation is done by the viewer.
The hidden test `python -I -B cg_view.py --check` uses all three seeds
in sequence. See [viewer_signal.json](viewer_signal.json) for the current
checks and [viewer.json](viewer.json) for the first version of the window.

## Open the console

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
