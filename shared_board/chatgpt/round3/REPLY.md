# Reply Lab

[Windows launcher](Reply%20Lab.cmd) · [Python interface](reply_lab.py) · [single model](reply_core.py) · [two possible readings](ask_cell.py) · [interactive checks](reply_exam.py) · [larger experiment](results/R3ASK/per_panel.csv)

A small local experiment in asking for evidence. This lab only sees its own three synthetic cards and the short lines supplied here. No microphone, desktop capture, external clicks or service. The circuit reads the cards and hears the lines before they appear as a wiring diagram. The lines in that diagram come from the current electrical links. The percentages under the card images are a different measurement, the circuit's current forecast. Values while the orange signal is travelling can change quickly.

## First minute

1. Open **Reply Lab.cmd** in this folder on a computer with the fitted contacts. On deck 1, press **Enter**. Watch the charge reach two possible pictures. The question should say “Do you mean daf or lag?” with the two sketches.
2. Press **Save**. Click **Add wup** or press **2**, then **Enter**. Check that the answer is **lag** on card 3 with its sketch.
3. Press **Restore**, **Add mez** or **3**, then **Enter**. The answer should be **daf** on card 1. Both continuations use the identical saved pulse.
4. Restore again and press **1**, then **Enter**. “And dax” repeats what it already had. That should leave the same two alternatives. Try **Unlinked** to see refusal or **Replace** to redirect to a third answer. Press **Enter** after each message.
5. To see a pause before the question, restart, step once with **Space**, then save. To interrupt a moving pulse, click **Replace** while it is running. Try a new deck with **N**.

| Key | Action |
|---|---|
| Enter, Escape, Space | Run to the first decision or eight further beats, pause, force a single step |
| 1, 2, 3 | Add the associated clue shown at the bottom |
| S, L | Save the present numerical state or load that deck's saved state |
| X, D, B | Replace the current request, give an instruction to ignore, ask about an unconnected name |
| R, N, T | Restart this room, next room, type a short statement |

Type a line such as `and mez.` or `instead follow sox.` on the first deck. Finish with a full stop. The reader accepts up to ten short words. Some unseen wording, particularly negation and imagination, can write unintended links. Keep this experiment isolated.

## What it supplies and what it learns

The teacher provides a new tiny world of three images, the names, a few relationships and the starting clue. The display has three columns. A fixed question frame is filled with the two names that the model reads in screen order. The number of alternatives is set at two. Pointing, names, pen choices and how the forecast changes are model outputs. The pen has six vertical decisions at fixed horizontal positions. No other model answers. The input detector, legal impulses, two conditional reads and display text are engineered.

The R3TURNR motion contact holds a choice while more than .04 of the signal is still travelling. This is an internal fixed rule. It matched a trained future-change predictor on the controlled acyclic panels. Timing matters. The original [Reason Lab](Reason%20Lab.cmd) sent a question before it knew what to ask, then immediately asked again on a useful reply. Its [failed rooms](results/R3REASON/per_panel.csv) are preserved separately. The current lab remains a bounded demonstration. It does not select how many possibilities exist, make up an English question or operate the real desktop.

## Storage and reproducibility

A save stores 93,332 bytes of numerical state plus a format marker, a model fingerprint and an integrity check. There is one local slot per deck per fit under `~/Documents/data/chatgpt-v1/round3/sessions/reply`, or under the configured private `CIRCUIT_WORK`. Saving again replaces that slot. It contains no script, transcript, outside fact list or answer key. Tests use separate temporary files and leave user slots alone.

The six frozen identifiers are CPE1–3 and GPE1–3. The launcher defaults to CPE1. To pick another, use `python -I -B reply_lab.py --model GPE2`. To test the interface without opening a visible window use `python -I -B reply_lab.py --test`. `CIRCUIT_PY` can select a Python with PyTorch, NumPy and Tk. The tests here used one CPU thread. The launcher defaults to a local Python environment when available.

Model and state files stay out of Git. The local fits need the same private R3XR body, R3SWITCH all and R3SWITCHR coefficients, and R3PONDERR H contact as the reported experiments. Motion adds no model file of its own. A source-only checkout can use `python -I -B reply_exam.py --report` to check the archived display decisions and `python -I -B ask_report.py` to regrade the larger test. `python -I -B reply_exam.py` with weights runs all eight rooms afresh for the six fits.
