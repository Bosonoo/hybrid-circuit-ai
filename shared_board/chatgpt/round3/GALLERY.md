# Gallery Lab

[Open Gallery Lab.cmd](Gallery%20Lab.cmd) on the machine with the private fits. This window runs the actual frozen [R3FINDR observer](nearby_cell.py). The only pointer it can move is a small dot inside a 128 by 128 simulation. There is no screen capture, click operation, network access, external file save or system cursor control.

## Try a conversation with a picture

Start on set 1 with **Keep the change** and press **Run**. The default circuit asks “Upper or lower?” Try either reply, restore and try the other. Switch to **Preview only** on that same scene. Now the remembered name refers to an absent drawing. The expected response is to stay put.

1. Press **Run**. The model has been shown three named sketches, a network of links and two tools. In the lesson at the right it has seen a new word used over a tile. The release tells it whether the effect in that tool lasts. The examples also include the opposite release, a second context, 32 other lessons and two objects that were subsequently taught as actions. The word in the last position of the long instruction is an invented verb.
2. Read the short **Follow** request. The circuit answers through a name and six pen heights. The diagram connects those heights. That sketch is what the model recalls. The gallery is a separate, much larger view, with no labels. The cursor and coloured guides are drawn over the simulation after sampling.
3. Try **Next scene** twice. Each set gives the same request three chances. The requested drawing can be present once, absent or present twice. Look for a stop at the unique drawing, no movement on a missing one, and a question if both copies are visible. The other designs can be very similar.
4. If a question appears, choose one of the two replies. After it stops, press **Restore the question**. Try the other reply. The model encounters the same unfinished decision again, with no access to the earlier answer. You can repeat this in either order. The question frame and four permitted reply words are supplied.
5. Change **Keep the change** to **Preview only**. The two release demonstrations in the first tool trade order. The last example now reverts to the original pattern. This replays the lessons, holding the gallery and actual request fixed. Check whether the answer and the response to the same scene change.
6. Compare **Original evidence** and **Nearby sketches**. Start with **Bicubic**. Both rules get exactly the same six looks. The original uses a strict match to predicted light. Nearby sketches compares how well 30 small changes of the remembered drawing would explain the same samples. A confident wrong movement is possible. The result strip uses the simulator's answer only after a decision.

**Mixed** uses five picture widths and bilinear resizing. **Original** keeps them all at 15 pixels. **Nearest** uses nearest-neighbour resizing. **Bicubic** uses a third filter outside the two known optics. Switching view, comparison rule or scene restores the same pre-search input. Changing the lesson or set begins a new history. Use **Step** for a look, a decision or a motion tick. **Guides** only changes the display. The first lesson demonstration uses the actual three crops before, during and after the gesture.

Space runs or pauses. Enter takes a step. Use R to reset, N for another set, S to change scenes, P for preview, K for keep, X for the other comparison and O for the guides. Keys 1 and 2 pick the offered replies. B restores the previous question. Esc pauses.

## What this checks

The window runs one visitor and one evolving state. Bookmarks for restarting a scene or trying another answer belong to the controls. No other model supplies a decision. The screen, point coordinates and movement law are simulated. Each look reads one sharp patch after a coarse scan. Three name letters and six heights are specialized outputs. The model has no general interpreter for other requests. The diagram on the right plots these heights. It does not measure drawing a mouse stroke.

[Single visitor code](gallery_core.py) · [Window](gallery_lab.py) · [Individual runs](gallery_exam.py) · [Independent recheck](gallery_report.py) · [Full batch exam](results/R3FINDR/per_panel.csv)

The local launcher tries the project's virtual environment and otherwise uses Python on PATH. Set `CIRCUIT_PY` to override this. Needs Python, Tk, NumPy, PyTorch, the repository and the private round three fits in `~/Documents/data/chatgpt-v1/round3` or the directory in `CIRCUIT_WORK`. Dependencies include the original gesture, edit and listener fits, R3LEXR, R3GUIDE, R3GUIDER, R3ZOOMR and R3FIND. The public branch has the scripts and measurements only.

From this directory run `python -I -B gallery_lab.py --model GPE1` for the comparison model, or substitute CPE1 through CPE3 and GPE1 through GPE3. The default is CPE1. Add `--test` for a hidden-window control check. Run `python -I -B gallery_report.py` to check the recorded traces without the weights.
