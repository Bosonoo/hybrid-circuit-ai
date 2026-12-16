# Circuit Studio

Open [Circuit Studio.cmd](Circuit%20Studio.cmd) on the original Windows setup, or use `python -I -B studio_app.py` from this directory. It runs locally on the CPU. No download, network service, real mouse control or access to the desktop image. The model files are private. See [the experiments](README.md) and [setup](#local-files).

## A five-turn lesson

Select **Run example** to watch the teaching gestures, messages, actual replies and motion. The example supplies only the inputs below. For your own lesson, start with **New**.

1. Click the first picture so it has a red dot. The initial dot is already on one. Send “This is a dax.”
2. Click a different picture. Send “This is a wug.”
3. Click the first again. Ask “What is this?”
4. Choose **Shuffle** to move the pictures. Send “Point to dax.” Watch the amber dot on the card.
5. Choose **Hide**. The camera now receives zero light. Send “Put dax left of wug.” Try “Put wug above dax.” The new page is drawn from the motion signals. **Replay** plays the existing movements again.

Suggestions only put text in the entry box. Edit them or enter your own, then press Return. The middle pane retains the last physical drawing until the next one. The conversation pane shows the real reply and, below, what reached the original speaker. The incoming sound can be surprising. An admitted personal name has a common carrier sound, while its actual letters enter the spelling contacts. A visual message activates a common internal question. A name answer has its own pulse at the start of the reply.

## Draw a new symbol

Click **Edit**. Draw inside a square with the left button. Right drag erases. **Clear tile** wipes only the selected square. Click **Done** and point to the completed square to teach it. Use thin, separated shapes and distinctive invented names, three to twelve letters. A name can be changed by pointing to the same shape and giving it a new name. Six picture groups are available. Very similar shapes can collide. Two identical names can suppress the answer. A blank or ambiguous gesture is a poor way to teach.

Select **Wave 24** to cycle through 0, 4 and 24. Send a fresh drawing request after each change. These are the number of local spreading steps allowed at a dead end. Compare a shape with branches. **Save SVG** exports only the ink, with a separate group for each press. There is no reference path or name stored in the picture. The grouping is a file format convenience, not an inferred object hierarchy.

## Personal state

- **Save** writes a new local, unencrypted snapshot with a version and damage check. It can contain names, pictures and personal information. Only numeric state and identification checks go in the snapshot. It excludes the visible chat, display page and camera.
- **Resume** loads the newest compatible local snapshot for that model. The camera and display start blank. Ask for something that was taught.
- **New** clears the active session including personal weights. Earlier saves stay on disk.
- **Sleep** is a different experiment. It updates a small set of personal name weights, then deliberately clears all fast state, including pictures, light and focus. Save first to keep a complete return point. Try “My dog's name is Melorin.” and after sleep ask “What is my dog's name?” Sleep itself does not write a file. Save the changed weights with **Save** if desired.

Use ordinary English letters, at most sixteen words and eighty characters. The original speaker handles a narrow set of topics. It can misunderstand messages, fail to decline, start a mistaken stroke or fill the page with a partial one. The bench has a 48 × 48 sensor with nine fixed tiles. The screen, movement and local export are isolated from other applications.

## Local files

Use the tested PyTorch and NumPy setup described in [the round three notes](README.md), a Python with Tk, and the original private v1.1 run3 archive at `~/Downloads/v1_run3_nets.tar` or the path in `CIRCUIT_NETS`. The additional weights live below `~/Documents/data/chatgpt-v1/round3` or `CIRCUIT_WORK`. The active experiments are R3FR, R3YR, R3Z, R3SLOW, R3GLYPH and R3FIELD. The launcher also accepts a local `CIRCUIT_PY` interpreter and `--model C1` through C3, or G1 through G3. **Save** writes under `sessions/names-R3CANVAS-U`. SVGs go in `sessions/names-studio-art`. No automatic restore. Keep this folder private.

Run `python -I -B studio_app.py --test` to exercise the Tk controls in an isolated temporary folder. [Independent grading](canvas_report.py) of the larger recorded interaction study uses the public result files and needs no private checkpoint.
