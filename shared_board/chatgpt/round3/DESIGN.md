# Design Lab

[Open Design Lab on Windows](Design%20Lab.cmd) or run `python -I -B design_lab.py` in this folder on the original setup. Press **Run example**. The tour takes over an empty session and types a sequence of messages. The trained model supplies the replies and gestures. Everything stays inside a simulated 48 × 48 board. There is no access to a real mouse or another app.

## Change just one word

1. Press **New**. Click the first thumbnail, type “This is a dax.” and press Enter. Click the second thumbnail and send “This is a wug.”
2. Send “My badge uses wug.” and “Your badge uses wug.” The counter above the message buttons shows how many choice rows have changed.
3. Send “Change my badge to dax.” Then try “Do not draw my badge.” Asking “What is your badge?” should still give Wug. “What is my badge?” should give Dax.
4. Click the first thumbnail again. Send “Call this daxil instead.” Save, press **New**, then **Resume** on the same model. Ask “What is my badge?” again. Watch whether the answer changes even though you have said nothing else about the badge.
5. Send “Point to my badge.” Change a gate or trade the signs as it moves. You can pause the electrical wave and advance one tick at a time. When it stops, press **Hide** and send “Draw my badge.” Export the stroke to SVG if you like.
6. Try the same steps again with just one word changed at step 3. Use “Change my badge to wug.” The destination, picture and current name should now all change together. The first picture still gets renamed.

The tour uses the first correction, changes the gate after 20 moves and hides the pictures for the drawing. It leaves the switches and current circuit available afterwards. For a new point request, show the pictures again. You can edit a preset before sending. The four buttons only put text in the entry box.

## What to expect

- The model recognises a restricted vocabulary and works best with the wording above. It may reply “I don't know.” to a refusal. Watch whether the hand stays put and the first choice survives.
- For a known picture, try a second use such as “My card uses daxil.” followed by “What is my card?” Use a single owner, a single purpose and a single taught name for a change. A missing or ambiguous contact can give an unexpected answer. The owner and purpose banks were discovered from very regular synthetic lessons. This is not open conversation.
- The three pages have different pictures. Try `--page 2` or `--page 3`. Each shows two nameable symbols on multiple signs. **New** clears the model and resets that page. Earlier saves stay in place. A save includes the numerical model state, not the current board, drawing or conversation. Restoring onto a different page can leave a remembered symbol with no visible destination. A new message can interrupt a trip.
- The [Current Lab guide](CURRENT.md) describes the colours, controls, camera, voltage and engineering limits. [R3PORTR](results/R3PORTR/per_panel.csv) and [R3PORTB](results/R3PORTB/per_panel.csv) include tests with unfamiliar words and restrictions on what gets credited.

## Local setup and checks

The same private files as [Current Lab](CURRENT.md#pause-and-return) are required, plus the matching R3FOLIOR and R3FORK files under the private fitted model folder. Defaults are `~/Documents/data/chatgpt-v1/round3` and `~/Downloads/v1_run3_nets.tar`. The Windows launcher uses `CIRCUIT_PY` if set. The other setup variables are in the [studio instructions](STUDIO.md#local-files). No automatic downloads. Public scripts do not include model files. Design Lab uses the R3PORTR snapshot format. Files under `sessions/names-R3PORTR` are **unencrypted** and may contain private information. Only give it test material you are comfortable keeping locally.

Use `--model C1` (default), C2, C3, G1, G2 or G3. Add `--test` for a hidden tour and isolated temporary export. Use `python -I -B design_test.py` to replay the public UI checks without opening a window or loading any private files. With local weights, adding `--jobs C1 C2 C3 G1 G2 G3` runs the full hidden-window test. The [window](design_lab.py) supplies scenario inputs through [the combined electrical rule](permit_cell.py). The [test](design_test.py) reads back the motion, answers and exported vertices.
