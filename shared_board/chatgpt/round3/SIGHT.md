# Sight Lab

A private simulated screen for the [stationary-target experiment](still_cell.py). The model moves a pointer only within the drawing shown on the left. There is no screen capture, operating system mouse control, clicking action, network connection or file save in the demonstration. The **Save this moment** button keeps one local bookmark in memory until the window closes.

## Try it

1. Open [Sight Lab.cmd](Sight%20Lab.cmd) on the machine with the fits. Choose **Changes**, then **Run**. The small square is already visible when the circuit starts. The change detector has no signal from it.
2. Choose **First look** and run again. This circuit gets an inspection at startup. Compare with **Surface**, which keeps a brightness estimate, and **Both**, which uses whichever of a change or a persistent contrast is stronger.
3. With **First look** selected, turn on **Delay first 8 ticks**. Run. The circuit still sees the coarse view, but the detailed view cannot confirm a position in those eight steps. Compare with **Both** on the same layout and delay.
4. To interrupt a movement, press **One tick** a few times after the square becomes available. **Save this moment**, choose a different location inside the picture and run. Use **Restore** and run again. Save and restore automatically pause movement.
5. Try another layout or a faint mark. A visible target does not guarantee that the model can find it. Change the target by clicking the grey scene, even while running. Choosing a viewing mode, a different brightness theme or the delay switch restarts the same layout.

The left picture is the actual simulated scene. The white block is its pointer. Blue outlines the cursor view, lime the larger inspection, orange the smaller checks. The lime ring marks a held destination and the blue trace shows recent motion. These guides are painted only after the observer reads the scene. The two small views show the persistent surface and the most recent change. The signal strength is a held activation, not a calibrated probability of correctness. The distance comes from the simulator solely for display.

**Controls.** Space runs or pauses. Enter steps once. Keys 1 through 4 change the input arrangement. D toggles the delay, S saves, L restores, N changes layout, R resets, O hides the guides. The clock shows simulated time. Display speed depends on the computer.

## Reproduce

The launcher uses the local circuit environment if present, or Python on PATH. Set `CIRCUIT_PY` to choose another Python executable. Requires PyTorch, NumPy, Tk and this repository including Y8. Keep the six R3STILL fits outside the repository under `~/Documents/data/chatgpt-v1/round3/R3STILL` or in `R3STILL` under `CIRCUIT_WORK`. [Training](still_fit.py) can regenerate them. The public branch contains no weights. From this folder run `python -I -B sight_lab.py --model GPE1` for the matched GRU or use CPE1 through CPE3, GPE1 through GPE3.

[Interactive checks](sight_exam.py) exercise the same simulator as the window. The user decides when to place or remove a marker here. The full [closed-loop exam](still_exam.py) has its own changing windows, automatic arrival and departure times and scoring. This is a companion demonstration for studying the eye. It has no language model, application control or general object recognition.
