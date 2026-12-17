# Verb Lab

[Windows launcher](Verb%20Lab.cmd) · [example and controls](verb_lab.py) · [test](verb_test.py) · [numerical rule](consent_cell.py)

**Use this in the simulation only.** A question about an edit or an imagined edit can still change the saved choice. An unfamiliar polite word can make it ignore a genuine request. It has no access to a real mouse, a live screen or other apps. Use made-up names and test pictures.

## See the whole experiment

Open **Verb Lab.cmd** and press **Run example**. The script supplies only messages, tool images, dots and scene changes. The circuit has to choose what to do, say the name, find the picture along a path that changes and draw it again once the board disappears. In the top strip, Start, Held and End are three actual views of a change. The right side shows what the circuit chose and whether a preference contact changed. A preview and a lasting edit can sound the same. Ask what stayed.

## Teach the same word two meanings

1. Press **New**. Click the first picture and send “This is a dax.” Click the second and send “This is a wug.” Send “My badge uses wug.” Then send “Your badge uses wug.”
2. Select **Tool A**. Enter `mep` under New word. Click **Show keep**. The sample ends on the new image. This is the only demonstration that mep keeps the change on this tool. The model gets the icon and pixels of the interaction, with no button name.
3. Click the first picture and send “Please mep my badge.” Ask “What is my badge?” Look for “Dax.”
4. Choose **Tool B**, leave the word as `mep` and click **Show preview**. The sample reverts after release. Click the first picture and send “Please mep your badge.” It should name the proposal. “What is your badge?” should still give “Wug.”
5. Return to **Tool A**. Say “My card uses wug.” Click the first picture and send “Please mep my card.” Then ask “What is my card?” The model has to recover the first convention.
6. With no dot, send “Point to my badge.” Flip gates or trade pictures during travel. Once the cursor stops, click **Hide** and send “Draw my badge.” **Export drawing** saves the actual pen path as an SVG under the private studio-art directory.

Try swapping the first demonstration after **New**. Keep every other step the same. You can also try another invented verb made of 1–10 letters. Use short requests. The edit listener has nine word sites of ten letters each. A one-letter rival such as `nep` is a separate word. Repeated conflicting demonstrations on one tool can mix. The last 16 observed changes share space across all tools. This is a small scripted vocabulary and simulator, with no guarantee outside the scored cases.

## What gets saved

**Save** records unencrypted numerical state in `sessions/names-R3STAMPR` under the private fitted-model directory. This includes **recoverable words and images**, personal design choices, the active destination, hand position and the moving field. Saves have an integrity check. **Resume** reads the most recent matching file on the current board. The chat transcript, current tool selection, teaching entry, scene changes and SVG are outside the circuit. Only the physical inputs from the current scene are available on the next step. Select the intended tool before the next request.

## Local setup

The default launch uses C1. Add `--model C2`, C3, G1, G2 or G3 to choose another fit. Use `--page 2` or `--page 3` for a different pair of pictures. The launcher uses `CIRCUIT_PY` when supplied. Python, PyTorch, NumPy, Tk, the [Design Lab private prerequisites](DESIGN.md#local-setup-and-checks), R3MEP D and R3STAMPR fitted tensors are required. Defaults are `~/Documents/data/chatgpt-v1/round3` and `~/Downloads/v1_run3_nets.tar`. Nothing is downloaded. No model weights or session files are in the repository.

For a local hidden tour run `"Verb Lab.cmd" --test` from a Windows command prompt. Run `python -I -B verb_test.py` to score the public widget records without private weights. To recreate the recordings locally use `python -I -B verb_test.py --jobs C1 C2 C3 G1 G2 G3`. Tests redirect saves and exports to a temporary private folder and verify the exported stroke coordinates.
