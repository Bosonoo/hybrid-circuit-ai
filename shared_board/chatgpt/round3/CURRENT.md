# Current Lab

[Open the Windows launcher](Current%20Lab.cmd) or run `python -I -B current_lab.py` in this folder on the original setup. The window runs on the CPU with a local copy of the model. You can teach it a symbol, change a road while it moves, and ask for ink from memory. Everything happens on a simulated 48 × 48 surface.

## Take a first trip

Press **Run example**. This starts an empty session. The tour points to the first picture, types “This is a dax.”, points to the other and types “This is a wug.” It asks “Point to dax.”, flips the gates after the twentieth move and finally hides the pictures and asks “Draw dax.” The tour supplies only those inputs. The replies, waits, movements, stop and pen contacts all come from the circuit. On a failure the tour may stop early.

For a harder comparison, press **New**, give the second picture the first name and the first picture the second name. Repeat exactly the same pointing request. Watch which direction the cursor chooses this time. The thumbnails put a red dot on one copy. You can also click the pictures directly. The other buttons on the left fill the message box. Press **Send** or Enter to speak.

## Read the experiment

- The **gold line** shows real past cursor positions. The small ring marks the current position. Open cells turn from dark blue through turquoise to warm yellow as voltage rises. Brightness follows a fixed cube-root scale to show faint currents. The displayed voltage is unscaled.
- Each camera window showing a recognised requested picture supplies the same voltage. The nearest copy along an open route usually wins. The gold rim follows the current at that window. The coral bars indicate closed switches.
- **Best input** is the largest of the neighbouring voltages and the local supply at the last decision. **Error bound** estimates how far the candidate voltages could still move if the present picture stayed still. Distant changes have less immediate influence. The hand checks for a reliable winning direction and a learned detection threshold. See [the circuit rule](quiet_cell.py).
- Use **Pause** and **Step** for a single beat. The speed button changes how many actual steps are displayed at once. It does not change the step rule. The display pauses after 256 ticks without a stop. The field stays charged.
- **Flip gates** changes the roads. **Trade pictures** moves the signs. **Hide** removes the picture and pointer planes. **Edit paths** allows left drag to close cells and right drag to open them. **Reset paths** restores the starting streets. Avoid placing a barrier on a sign if you want it to remain active.
- A new message interrupts the previous request. The hand shares its position with the pen. After drawing, the tip can be off the roads. Start a new trip from **New** for a centred cursor. There is no automatic repositioning.
- **Export drawing** writes the visible strokes as an SVG in the same private studio-art folder as Circuit Studio. This is an output view. It never supplies a reference route.

## Pause and return

**Save** pauses and writes one numeric circuit snapshot, including picture associations, the current hand, a pending request and the travelling voltages. These files can contain personal information and are not encrypted. **Resume** reads the newest compatible snapshot for this model. The current camera and roads stay as you see them. No chat, trail, travel counter or visible drawing is used to answer after restore. Press **Run** if a trip was in progress. Earlier saves stay in place after **New**.

The original private v1.1 archive, fitted R3FR, R3YR, R3Z, R3SLOW, R3BOUND, R3FIELD and R3DC weights, Tk, PyTorch and NumPy are needed. See [Circuit Studio setup](STUDIO.md#local-files) for the paths and environment variables. The default uses `sessions/names-R3WAYR`. Add `--original` to use the older timing rule and its `sessions/names-R3WAY` saves. The two snapshot formats stay separate. No automatic download or network connection. Use `--model C1`, C2, C3, G1, G2 or G3, and `--page 1`, 2 or 3.

## Limits

This is a research demonstration. It expects short English messages, at most 16 words, 12 letters per word and 80 characters. The speakers handle a small set of topics. They can mistake a statement for an instruction and misread a refusal. No real desktop, clicks or automatic actuation. The pictures sit in fixed camera windows, streets use an aligned colour layer, and the routing and confidence rule have deliberately strong engineering priors. A favourable result tests that combination. It does not show general scene understanding.

Use `python -I -B current_recheck.py` for the public recorded checks of the default, `python -I -B current_test.py` for the original and `python -I -B current_lab.py --test` for an isolated tour with the local private weights. The [larger study](quiet_report.py) independently replays the recorded speech, paths and drawing. Both reporting scripts work from the recorded results without loading a trained model.
