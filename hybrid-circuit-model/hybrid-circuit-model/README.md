# Hybrid virtual-physical network

A small model that is a simulated electrical circuit. Current flows through its
virtual weights (learned conductances), its state is the charge on its nodes,
and its outputs are two lines. Since W1, the circuit can also make its own
waves on those lines, and commands retune them. Through the ULX3S bridge, those two lines become
real wires: the board drives them with the model's output voltages, measures
what the real loads draw, and that real current flows back into the model every
millisecond. The engineering plan is the "Hybrid virtual-physical network:
engineering plan" doc.

## Status

| Stage | Result | Evidence |
| --- | --- | --- |
| M0 setup | Done | `check_env.py` |
| M1 continuous state | PASS: exact update within 0.0001% of the line range of a reference solver, at 2, 1 and 0.5 ms steps | `reports/m1_continuity.json` |
| M1 fixed split, local rule | PASS: coupled learning reaches 60 / 30 / 10 within 0.2 points on 3 wirings | `reports/m1_split.json` |
| M2 four commands (simulation) | PASS 7 of 7 | `runs/m2_final_tests.json`, `reports/m2_response.png` |
| M2 transfer ("line 2 down" never trained) | Partial: the unseen command moves line 2 the right way 100% of the time, but only about half as far, so 61% clear the 2% mark (target 90%) | `runs/m2_holdout_10_ft_tests.json` |
| M3 local learning on the commands | Not reached: both local rules fall far short of backprop (table below) | `runs/m3_*_tests.json` |
| M4 bridge, simulated board | PASS with resistor lines: the tie loop matches the circuit alone within 0.02% of range. With bare red LEDs, the circuit trained on resistors keeps direction but not independence, and its levels creep | `runs/m4_tie_*.json`, `reports/m4_tie.png` |
| M4 bridge, real board | Running on the ULX3S (2026-11-26): testbench PASS, built (849 flip-flops, 968 LUTs, 121.8 MHz max against 25 MHz needed), loaded with fujprog, answers 500 of 500 frames and again after its watchdog trips. Round trip 16 ms with Windows' default FTDI latency timer. ADC not yet checked: it reads 0 V with nothing wired to J2 | `fpga/`, `hil/`, `logs/` |
| M5 LEDs in the loop (simulated LEDs) | Partial: retrained with LEDs, the circuit lights them and steers them (direction 97-100%, independence 100%), but holds a level 2 to 4 times less steadily than with resistors | `runs/m5_*`, table below |
| W1 waves (simulation) | PASS 7 of 7: the circuit makes its own waves; commands set line 1's pulse width (brightness) at a fixed peak voltage and line 2's pulse rate, and both hold. Driving simulated red LEDs through the tie loop works without retraining | `runs/w1_final_tests.json`, `reports/w1_waves.png` |
| W1 waves on the real board (open loop) | PASS 3 of 3 (2026-11-26): the circuit played on the ULX3S's jack in real time for 45 s while the PC's LINE IN recorded both lines. 99.8% and 99.9% of the circuit's pulse edges appeared on the real lines (timing spread 0.3 ms); real line 1 duty within 0.17 points of the circuit's (95%: 0.3), real line 2 rate within 0.01% (95%: 0.05%); every command moved the right real line the right way (20 of 20, 23 of 23) while the other stayed within 0.07% rate / 0.22 duty points. Line-in time constant fitted at 51 and 73 ms. Not yet tied in: nothing measured is fed back | `logs/listen.json`, `logs/listen.png` (on the home PC) |
| Goal 2 drawing app and Pico mouse | Written; app server tested here; Pico code not yet run | `app/`, `pico/` |
| Ear test: LFM3's frozen audio encoder hears the real lines (handoff build step 3) | PASS (2026-11-27). Three 4-minute line-in recordings of W1 holding many levels (`hil/ear_record.py`; 100% of edges found, no gaps). A linear probe on LFM3's frozen encoder, trained on two sessions, read the held-out session's line 1 duty with R² 0.986 and line 2 rate with R² 0.948 (shuffled-label floor −0.05 / −0.58; `listen.py` ceiling 0.997 / 1.000). The plain spectrogram did better still (0.999 / 0.997) | `runs/ear/s1..s3`, `lfm3/logs/ear_test.json` |
| Board tools: MCP server, LFM3 calls it (handoff build step 1) | PASS (2026-11-26). LFM3-Omni-2B picked the right tool and arguments for 10 of 10 held-out spoken requests (synthetic voices; 10 of 10 typed; 3 of 3 non-board questions called nothing). A spoken "Please draw a circle on the board." drew it on the real board: closing gap 1.68% (pass mark 3%), radius spread 3.62%, 21.1 s, loop 993 frames/s. In simulation all 12 drawings (2 shapes × 3 sizes × 2 seeds) pass the drawing test's marks | `logs/board_server.jsonl`, `logs/board_sizes_sim.json`, `lfm3/logs/board_tools_*.json` |

M2 scores for `runs/m2_final.npz`, all on the exact update:

| Test | Result | Pass mark |
| --- | --- | --- |
| Direction (288 commands) | 100% | 99% |
| Other line within 1% of range | 100% (95th percentile 0.41%) | 95% |
| Holding, worst drift per 10 s | 0.76% of range | 1% |
| Range edges | No overshoot | No overshoot |
| Repeats and reversals | 100% | 97% |
| Starts pushed near the edges (12-95% of range) | 97.9% | 97% |
| Step invariance (half step; reference solver) | 0.0003%; 0.0004% | 1% |

### W1: the circuit makes its own waves

Same physics, new wiring (`model/wave.py`): each line is driven by a ring of
three inverting stages, a small node pulled up from the source and pulled down
by a link gated by the stage before it, the way transistors make a ring
oscillator. Nothing outside the circuit makes the wave.

- Line 1 pulses at a steady ~22 Hz. A memory node opens a pull-up on a ramp
  that the ring resets every cycle, so the ramp crosses the output gate sooner:
  longer pulses at the same peak voltage (2.0 V), a brighter line. Across the
  memory's range the pulses fill 28% to 53% of each cycle.
- Line 2's memory node opens pull-ups on every stage of its ring, so it charges
  faster and pulses faster (5.5 to 20 Hz across the memory's range).
- Commands write the two memory nodes exactly as in M2. Gates draw no current,
  so the waves never drain the memory that sets them.
- Each output is push-pull: pulled up during a pulse, pulled down between
  pulses, so the line falls between pulses whatever hangs on it.

Commands: 00 / 01 make line 1 dimmer / brighter, 10 / 11 make line 2 slower /
faster. Trained with backprop through time over explicit midpoint steps
(Euler's lag on the gates made the waves about 7% slow); every test runs on
the exact update.

| Test (`runs/w1_final.npz`, exact update) | Result | Pass mark |
| --- | --- | --- |
| Direction (192 commands) | 100%; median step 5.3% of the brightness range, 9.4% of the rate range (about +12%) | 99% |
| Other line within 1% of its range | 100% (95th percentile 0.04%) | 95% |
| Line 1 peak voltage unchanged | 100% within 0.01 | 95% |
| Waves present in every window, and after 10 s | 100% | 100% |
| Holding, worst drift per 10 s | brightness 0.66%, rate 0.57% | 1% |
| Repeats and reversals | 100% | 97% |
| Continuous state: half step; fine reference solver | brightness 0.12%, rate 0.28%; 0.17%, 0.37% | 1% |

Through the tie loop with a simulated board (`hil/wave_tie.py`), the same
circuit, trained only with fixed loads, drives bare red LEDs without
retraining: every brightness command moves line 1's LED current the right way
(median +8.9% per command, up to 8.2 mA peaks), every rate command moves line
2's rate the right way (median +6.5%), and the other line changes by under
0.1%. Pulse width sets brightness without changing the voltage, so the LED's
own curve no longer gets in the way.

```
python train_waves.py --iters 600 --out runs/w1_waves.npz          # then see runs/w1_lineage.json
python tests/test_w1_waves.py runs/w1_final.npz
python -m hil.wave_tie --run runs/w1_final.npz --load led
python reports/make_wave_figure.py runs/w1_final.npz
```

### M3: local learning rules against backprop

Same circuit, same task, same designed start. Backprop is the 1500-step
`m2_all` run, before its fine-tunes.

| | Backprop | e-prop, local signal | e-prop, random feedback |
| --- | --- | --- | --- |
| Training steps | 1500 | 1500 | 600 |
| Direction | 100% | 28% | 6% |
| Moves the right way at all | 100% | 86% | 80% |
| Median move | 5.6% of range | 0.7% | 0.6% |
| Other line within 1% | 100% | 98.6% | 86.6% |
| Holding, worst drift per 10 s | 1.38% | 1.92% | 3.53% |
| Tests passed | 6 of 7 | 3 of 7 | 2 of 7 |

The local rules learn a response with mostly the right sign, but when the
independence and holding terms phase in they shrink it rather than shape it:
their gradient estimates point roughly the right way at the start (cosine 0.52
with the true gradient for the local signal, 0.06 for random feedback) and
almost nowhere once the circuit is partly trained. For now the working route
is backprop in simulation, then fine-tuning with the real lines in the loop.

### M4 and M5: the tie loop with a simulated board

Six random sequences of six commands each, then 10 s with no commands, run
through `hil/tie.py` against `hil/board_sim.py` (DAC behind 75 ohms, 12-bit
ADC with noise, one-step delay). Holding here starts 0.6 s after the last
command, so it includes some settling; the circuit alone scores 1.8% on it.

| Circuit | Lines | Direction | Other line within 1% | Median move | Worst / median drift per 10 s | Line current |
| --- | --- | --- | --- | --- | --- | --- |
| `m2_final` (trained on fixed loads) | 220 ohm resistors | 100% | 100% | 5.0% | 1.8% / 0.4% | up to 6 mA |
| `m2_final` | red LEDs | 100% | 33% | 4.2% | 33% / 21% (levels creep) | up to 4.3 mA |
| `m5_led_sim` (retrained with LEDs) | red LEDs | 97.2% | 100% | 5.0% | 1.4% / 0.4% | under 0.9 mA: dark |
| `m5_led_band_c` (LED band, no drift penalty) | red LEDs | 100% | 100% | 4.7% | 13.0% / 7.2% | up to 6.6 mA |
| `m5_led_band_d` (LED band, drift penalty 0.3) | red LEDs | 97.2% | 100% | 3.4% | 7.3% / 3.6% | up to 7.3 mA |
| `m5_led_band_b` (LED band, drift penalty 1.0) | red LEDs | 83.3% | 100% | 2.6% | 3.6% / 1.5% | up to 7.3 mA |

What this shows:

- With resistor lines the tie loop reproduces the circuit exactly, so the
  loop itself (units, timing, the one-step delay) is sound.
- A bare LED draws almost nothing below about 1.7 V, so the circuit trained on
  fixed loads loses its load and its levels creep upward.
- Retrained with the LEDs in the loop on the original task, the circuit found
  the easy way out: it keeps both lines below the LEDs' turn-on voltage, where
  they act as if disconnected. It works, but the LEDs stay dark.
- Asking for levels in the band where red LEDs conduct (`--band 0.5,0.25`:
  1.7 to 2.4 V) lights them, but holding there is harder: the circuit trades
  response size against drift. `m5_led_band_d` is the best balance so far.
  The likely fix is slower memory nodes (a larger capacitance range for the
  slow nodes), which would cut drift without shrinking the response.

## How M2 was trained

Training from random starting values reached only about 37% of commands (see
`runs/lineage.json`). Training from a designed starting point works: half the
slow nodes are assigned to each line, start nearly isolated, and have their
"which way" link opened by their line's "which line" sign (`designed_params` in
`model/circuit.py`). Every value is still learned. The full sequence:

```
python train_commands.py --designed --iters 1500 --lr 0.03 --ramp-start 150 --ramp-len 300 --out runs/m2_all.npz
python train_commands.py --init runs/m2_all.npz --iters 500 --lr 0.01 --ramp-start 0 --ramp-len 1 --slope-weight 0.6 --seed 11 --out runs/m2_all_ft.npz
python train_commands.py --init runs/m2_all_ft.npz --iters 800 --lr 0.01 --ramp-start 0 --ramp-len 1 --slope-weight 1.5 --hold-weight 1.0 --margin 0.035 --seed 21 --out runs/m2_all_ft2.npz
python train_commands.py --init runs/m2_all_ft2.npz --iters 500 --lr 0.008 --ramp-start 0 --ramp-len 1 --slope-weight 1.5 --hold-weight 1.0 --margin 0.05 --seed 41 --out runs/m2_all_ft4.npz
```

`runs/m2_final.npz` is a copy of `m2_all_ft4.npz`. Each stage takes 3 to 9
minutes on one CPU core.

## The tie loop (M4)

Every 1 ms step (`hil/tie.py`):

1. the circuit takes one exact step, with each output node losing the current
   last measured on its real line;
2. each output node's voltage (x 3.3 V) becomes its DAC's raw voltage;
3. the board drives the two lines and replies with the jack voltages its ADC
   measured over the step that just ended;
4. each line's real current is (raw voltage - jack voltage) / 75 ohms.

The DAC's own 75-ohm output resistance is part of the real circuit, so nothing
corrects for it, and no extra resistors are needed: a bare red LED on the jack
draws at most about 10 mA at the bridge's 2.64 V ceiling. The circuit's fixed
line loads (0.5) are removed in the tie; the real loads replace them.

## At home: bringing up the real board

You run these steps on the PC the board is plugged into; Claude's shell can't
reach USB. `run.bat` does each step and saves its output in `logs\`, where
Claude can read it. `bringup.bat` (double-click it) does steps 1 to 6 in one go,
installing Python from python.org if there is none, and stops at the first problem. Open Command Prompt in this folder (type `cmd` in File
Explorer's address bar and press Enter), then:

1. Install OSS CAD Suite: from https://github.com/YosysHQ/oss-cad-suite-build/releases/latest
   download the `windows-x64` `.exe`, run it, and extract it to `C:\` so you get
   `C:\oss-cad-suite` (no spaces in the path). Elsewhere: `set OSS_CAD_SUITE=<its path>` first.
2. `run setup` installs numpy, matplotlib and pyserial.
3. `run sim` runs the FPGA testbench; it must end with PASS.
4. `run build` builds `fpga\bridge.bit`.
5. With the board on the USB port labelled **US1** (not US2), `run prog` loads
   it with fujprog, which works with Windows' normal FTDI driver, so the
   board's COM port keeps working (don't install the Zadig driver). It loads
   the FPGA's memory, not its flash: after every unplug, run it again. While it
   runs, LED D0 blinks about 1.5 times a second and D1 stays lit while no
   frames arrive (lines held at 0 V).
6. `run check` finds the board's COM port and checks it answers 500 frames, and
   again after its watchdog trips. If it says round trips are slow, set the COM
   port's latency timer to 1 ms (Device Manager, Ports, USB Serial Port, Port
   Settings, Advanced); results don't depend on it, only speed.
   Then `run play`: with LEDs on a jack breakout (step 9 says how), the wave
   circuit plays on them in real time and you steer it from the keyboard. It
   needs no J2 wires, because the LEDs aren't part of the circuit yet: the
   circuit uses its own model of the line loads. `run waves` (step 10) is the
   real tie.
   No LEDs? An ordinary aux cable from the board's jack to the PC's blue LINE IN
   turns the PC into the meter: `run listen` (or double-click `listen.bat`)
   plays the wave circuit for 45 s with a command every second while the
   line-in records both lines. A line-in blocks steady voltage, so it fits and
   undoes that capacitor, then checks that the real lines carry the circuit's
   pulses, that their duty and rate follow the circuit's, and that each command
   moves the right line the right way. Results: `logs\listen.txt` and
   `logs\listen.png`. Not the green LINE OUT: that is an output, like the board's.
   Then `run draw` (or double-click `draw.bat`), the drawing test: with the same
   cable, the real lines steer a cursor in a page that opens in the browser.
   Line 1's duty above or below its resting value moves it right or left, line
   2's rate up or down; a pen holder watches the cursor and sends the circuit
   its commands (at most one every 0.35 s, never more than about two steps from
   rest) to draw a circle, then a square, scored by `app/shapes.py`. It predicts
   each command's real step from a table measured on the circuit (down steps are
   bigger than up steps), and when the cursor must stand still at a corner it
   takes the lines' value there as the new zero, like lifting a mouse. Results:
   `logs\draw.txt`, `logs\draw.png`, and the strokes in `app\sessions`.
7. Wire it, with the design running and the lines at 0 V (D1 lit):
   - a 3.5 mm plug breakout in the pink audio jack: tip = line 1, ring (ring 1)
     = line 2, sleeve = ground. On a 4-contact breakout, leave ring 2 empty;
   - J2 has no pins fitted on a new board: solder a header strip (at least the
     two holes at column 14) first. Then an ADC wire from the tip terminal to
     J2's pin **14 on its "−" row** (GN14, ADC input 0) and one from the ring
     terminal to **14 on its "+" row** (GP14, ADC input 1). No ground wire is
     needed: the jack's sleeve is the board's ground. Go by the numbers printed
     beside J2, never by counting holes: power pins share the header (J2's 5 V
     pins are at the far end, next to the label 27 and US2), and GPIO pins
     aren't 5 V tolerant;
   - no LEDs yet. Unplug the two J2 wires before the board is next powered up,
     and reconnect them after loading the design again, because whatever design
     is in the board's flash runs first and may use those pins.
8. `run calibrate open` (no LEDs): each line's reading should rise steadily from
   0 V to about 2.64 V; if it stops rising early, the ADC's range is lower than
   assumed, so stop and check. If line 1's sweep shows on line 2's column, the
   two J2 wires are swapped. Without the J2 wires, use `run calibrate firstlight`
   instead: it still sweeps the lines (LEDs on them light up step by step) but
   measures nothing.
9. Add the red LEDs (long leg, the anode, to the tip or ring terminal; short leg
   to sleeve; no resistors needed: the board's 75 ohm output and the 2.64 V
   ceiling keep them under about 10 mA), then `run calibrate loaded`.
10. `run waves` runs the wave circuit on the real lines. For the steady-level
    circuits: `py -3 -m hil.tie --port auto --run runs/<circuit>.npz --open-cal runs/calibration_open.json`.
11. Fine-tune on the measured LED curves (M5):
    `py -3 train_commands.py --init runs/<circuit>.npz --load cal:runs/calibration_loaded.json --band 0.5,0.25 --iters 500 --lr 0.008 --ramp-start 0 --ramp-len 1 --slope-weight 1.0 --hold-weight 1.0 --out runs/m5_led_real.npz`,
    then step 10 again with the new circuit.

On Linux or macOS, `python fpga/build.py sim|build|prog` does steps 3 to 5.

## Goal 2 preparation

- `python app/server.py` on the main PC, then open `http://<main PC address>:8765/`
  in a browser on the second computer. Demonstrate mode records your own strokes;
  watch mode locks the pointer and records the raw mouse movement the Pico makes.
  Recordings go to `app/sessions/`; `app/shapes.py` scores circles and squares.
- `pico/code.py` (CircuitPython with `adafruit_hid`): reads the two lines on GP26
  and GP27 and moves the second computer's mouse; nothing moves unless the arm
  switch on GP15 is closed, and each report is capped at 12 pixels.

## Board tools (MCP server)

`hil/board_server.py` gives the board four tools over MCP (stdio). Callers send goals, never frames: the
1 kHz loop, the line-in measurements and the pen holder all run inside the server (`hil/board.py`).

| Tool | What it does |
|---|---|
| `draw_shape(shape, size)` | circle or square; small, medium (the drawing test's) or large. About 15-30 s; returns the shape's score and saves the session in `app/sessions/` |
| `move_line(line, direction, steps)` | the usual commands: line 1 up/down = brighter/dimmer, line 2 up/down = faster/slower; at most 2 steps either way from rest |
| `read_lines()` | line 1's duty and line 2's rate measured on the real lines, the resting values, and steps from rest |
| `lines_off()` | stops the loop; both lines to 0 V |

- **The loop:** it starts on the first call and switches the lines off by itself after 2 minutes without a call. The bridge's 50 ms watchdog still covers a crash.
- **The drawing page:** it opens in the browser on the first drawing (`--no-page` stops that).
- **The log:** every call is logged to `logs/board_server.jsonl`.
- **Running it:**
  - `--sim` uses the simulated board and line-in.
  - It needs numpy, pyserial, sounddevice and `mcp` 2.x. `lfm3\.venv` has them all:
    `..\..\lfm3\.venv\Scripts\python.exe hil\board_server.py [--sim]`
- **Who uses it:** LFM3 calls it through `lfm3\board_agent.py` (the LFM3 Chat app's *Board tools* switch). Any other MCP client can use it too.

## Layout

```
model/      circuit.py (the circuit and its physics), update.py (exact update, reference solver),
            wave.py (the wave circuit, W1)
tasks/      streams.py (commands -> input streams), commands.py (the four-command task),
            waves.py (the wave task: brightness, peak and rate features)
learn/      coupled.py (local rule, fixed split), backprop.py (backprop through time: Euler or
            midpoint steps, line loads), eprop.py (local rules for M3)
hil/        protocol.py (bytes), link.py (serial, finds the board's port), board_sim.py (simulated board),
            check_board.py (first contact with the real board), play.py (real-time keyboard play),
            listen.py (records the real lines through the PC's LINE IN and scores them),
            draw.py (drawing test: the real lines steer a cursor; app/live.html shows it),
            loads.py (line load curves), tie.py (the tie loop), calibrate.py,
            wave_tie.py (the wave circuit through the tie loop),
            board.py (the board as a service: one 1 kHz loop for draw / move / read / off),
            board_server.py (board.py as an MCP server),
            ear_record.py (line-in recordings of W1 holding many levels, for the ear test)
fpga/       bridge_top.v, lib.v, tb_bridge.v (testbench), ulx3s_bridge.lpf (pins), build.py
app/        index.html, server.py (standard library only), shapes.py (scoring)
pico/       code.py (CircuitPython mouse)
tests/      one script per pass test; each prints PASS or FAIL and writes a report
runs/       trained circuits (.npz), training logs and test reports
reports/    M1 reports and figures (make_figures.py, make_tie_figure.py)
check_env.py        what this computer has for each stage
run.bat             Windows helper: each at-home step, with its output saved in logs\
bringup.bat         Windows: the whole first bring-up in one go (installs what's missing)
play.bat, listen.bat, draw.bat  Windows: double-click versions of run play, run listen and run draw
train_commands.py   training (M2, M3 with --learner, M5 with --load and --band)
train_waves.py      W1 training
```

## Running

```
python check_env.py
python tests/test_m1_continuity.py              # M1: the state is continuous
python tests/test_m1_split.py                   # M1: fixed split by a local rule
python tests/test_gradients.py                  # backward pass matches finite differences (with and without LEDs)
python tests/test_m2_commands.py runs/m2_final.npz
python tests/test_w1_waves.py runs/w1_final.npz
python -m hil.tie --load resistor               # tie loop with the simulated board
python -m hil.tie --load led
```

Only numpy is required (pyserial for the real board, matplotlib for figures).
The tests use SciPy's adaptive solver as the reference when it is installed,
and a fine-step Runge-Kutta solver otherwise.

## Units

Voltages are in units of the source voltage (1.0 = 3.3 V at the DAC). Line
levels are scored against a range of 0.6 (or the `--band` range). Model
conductance 1.0 is 1/147.5 ohm, so the fixed line load of 0.5 equals 75 + 220
ohms, and model current 1.0 is 22.4 mA. Time is in seconds; the update step is
1 ms. A command pulse lasts 100 ms.
