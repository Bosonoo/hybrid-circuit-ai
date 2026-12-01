# LFM3-Omni-2B on this PC (step 2)

Set up and tested 2026-11-26. Everything runs locally and offline on the RTX 4080 SUPER.

## LFM3 Chat, the desktop app

Double-click **LFM3 Chat** on the desktop. The model takes about 10-20 seconds to load, then:
- **Type** and press Enter (Shift+Enter for a new line).
- **Speak:** hold the *Hold to talk* button (or hold **F9**) while you talk, then let go.
- **Speak replies:** on, it answers in voice and text through the default speakers/headset. Off, text only (much faster).
- **Show what it heard** writes out what it understood from your voice before it answers.
- **Mic:** picks the input. It starts on the Windows default (on 26 Nov that was the Logitech StreamCam; the G435 headset is in the list too). The board's Line In is left out on purpose.
- **Stop audio** cuts a spoken reply short. **New chat** forgets the conversation.
- **Board tools** (on by default) let LFM3 use the board: "draw a circle", "draw a big square", "make line one brighter", "slow line two down", "what are the lines doing?", "switch the lines off".
  - **What you see:** each tool's result appears in grey in the chat, and the drawing page opens in the browser.
  - **What you need:** the board on US1 with the bridge loaded, and the aux cable in the blue LINE IN.
  - **When the board isn't ready:** LFM3 tells you what went wrong (for example "run prog").
  - **When it's off:** with the switch off, replies come straight from LFM3 as before.

It keeps no transcript. Closing the window forgets the chat. Only `logs\app.log` is written: start-up, timings and errors, no chat text.
If something goes wrong, run `LFM3 Chat (console).bat` instead: same app, with a console that shows errors.
To rebuild the shortcut or icon: `.venv\Scripts\python.exe make_shortcut.py`.

## Files

| File | What it is |
|---|---|
| `app.py` | The desktop app (Tkinter; the model runs on a worker thread) |
| `lfm3_core.py` | Small wrapper: load, `generate` (text / audio / interleaved), `tts`, `asr`. Shared by the app and the test |
| `test_lfm3.py` | The step 2 test. `--play` also plays the speech |
| `make_shortcut.py` | Draws `lfm3.ico` and makes the desktop shortcut |
| `board_agent.py` | MCP client for the board server (`hybrid-circuit-model\hil\board_server.py`) and the agent loop: LFM3 calls tools, the results go back, LFM3 answers |
| `test_board_tools.py` | Build step 1: spoken requests → tool calls (`--set dev`, `--set test`), and `--set none --real-draw` for the real board |
| `attach.py` | Build step 2: the new parts (side branch, motor head, body-token door) on forward hooks, all starting switched off |
| `identity_check.py` | Build step 2: proves the switched-off parts leave LFM3 exactly unchanged. Fixed inputs in `identity\`, parts in `parts\` |
| `ear_test.py` | Build step 3: probes LFM3's frozen audio encoder on line-in recordings of the board (made by `hil\ear_record.py`) |
| `requirements.lock.txt` | Exact package versions in `.venv` |
| `logs\lfm3_test.json` | Last test results; the WAVs it made are beside it |

## Environment

`.venv` (3.7 GB), Python 3.14.6:
- torch 2.14.1+cu130 (CUDA 13.0) and torchvision 0.29.1+cu130, from download.pytorch.org;
- transformers 5.24.1, torchcodec 0.17.0, accelerate, librosa, soundfile, sounddevice and pillow, from PyPI.

The model is loaded from `..\models\LFM3-Omni-2B` with `trust_remote_code`.
- **Audit of the bundled code (26 Nov):** it imports only torch, torchvision, transformers, numpy and (if present) triton. There are no network calls, processes, `eval`/`exec`, pickle or file deletion.
- **`kernels` is deliberately not installed.** With it, transformers can fetch kernel code from the Hugging Face hub.
- `lfm3_core.py` sets `HF_HUB_OFFLINE=1`.

## Test results (2026-11-26, `logs\lfm3_test.json`)

All core tests pass.

| Test | Result |
|---|---|
| Load | 3.4 s after imports (18 s cold from the shortcut); 4.48 GB on the GPU, peak 4.51 GB |
| Text chat, two turns | "The Golden Gate Bridge..." then "...opened in 1937." (1.6 s for both) |
| Voice out (TTS) | Two sentences, 3.0 s and 3.8 s of speech, made 1.1-1.4× faster than real time |
| Voice in (ASR) on the model's own speech | Both sentences word for word (WER 0.0), about 0.5 s each |
| Spoken question → text | "The capital city of Australia is Canberra." (0.5 s) |
| Spoken question → voice + text | 5.4 s of speech in 5.0 s; transcribing the speech back matches the text exactly |
| Spoken request → tool call | `draw_shape(shape="circle", size_cm=3)`, correctly formed (1.1 s) |
| App, driven end to end | Typed turn with spoken reply, voice turn, text follow-up that relies on the voice turn: all correct. Mic opens. |
| App with a real voice | Kayne spoke into a real mic, 26 Nov: works fine |

## Board tools, build step 1 (2026-11-26)

**Pass mark:** 10 of 10 spoken requests give the right tool call, and the board draws the circle with a closing gap of 3% or less. **PASSED.**

| Check | Result |
|---|---|
| Held-out spoken requests (`logs\board_tools_test.json`) | 10 of 10 right tool and arguments |
| Same requests typed (ceiling) | 10 of 10 |
| Non-board questions | 3 of 3 called no tool |
| Dev set (`logs\board_tools_dev.json`) | 10 of 10 spoken, 10 of 10 typed, 3 of 3 |
| Real board (`logs\board_tools_real_draw.json`) | Spoken "Please draw a circle on the board." → `draw_shape(circle)` → closing gap **1.68%**, radius spread 3.62%, 21.1 s. LFM3: "A medium-sized circle has been drawn on the board." |
| App with board tools (simulated board) | Typed move, spoken small circle (PASS, gap 1.39%), and a plain question with no tool call; spoken replies after each |

**Fixed 27 Nov: follow-up requests in the same chat.** In the app on 26 Nov, only the first board request in a chat called a tool. Later ones (for example "now draw a square") called nothing, and LFM3 said it had drawn anyway.
- **The cause:** the chat history kept only the final answer, so LFM3 copied earlier answers instead of calling tools.
- **The fix:**
  - `run_turn` now returns the tool calls and their results, the app keeps them in the history, and history is trimmed only at the start of a user turn.
  - The system prompt now says every request needs its own tool call, and to claim an action only when a tool result says so.
- **The new test:** several requests per chat (`test_board_tools.py --chats dev|test`, with `--old` for the 26 Nov behaviour as the floor). Each turn is scored, and an answer claiming an action without a tool call counts as a false claim.

| Several requests per chat | 26 Nov design (floor) | Fixed |
|---|---|---|
| Dev chat, 8 turns, spoken (`logs\board_chats_dev*.json`) | 3/8, 5 false claims | **8/8, 0** |
| Held-out chats, 12 turns, spoken (`logs\board_chats_test*.json`) | 6/12, 4 false claims | **12/12, 0** |
| Held-out chats, typed | 8/12, 4 false claims | 12/12, 0 |

The tools in these runs were answered by a stand-in board with realistic results, which tests LFM3's decisions without 25 s drawings. The single-request sets, re-run under the new prompt, still score 10/10 spoken and 10/10 typed, with 3/3 non-board questions calling no tool, on both dev and test (the 26 Nov runs are kept as `*_26nov_prompt.json`). In the app on the simulated board, four board requests in one chat ("draw a small circle", "now draw a small sqaure", "make line one brighter", "what are the lines doing?") all called their tools and acted.

How the request sets were run:
- **The voices are LFM3's own speech output,** four synthetic voices in turn. They are not a real person; Kayne's real-voice check of the app was informal.
- **Tuning on the dev set wasn't needed.** It passed 10 of 10 first time, so the system prompt and tool descriptions were frozen as written.
- **The held-out set was run once.**

Sizes in simulation (`hybrid-circuit-model\logs\board_sizes_sim.json`, seeds 1-2):
- **Medium circles:** closing gap 2.1-2.2%.
- **Large circles:** 1.8%.
- **Small circles:** 3.05-3.19%, over the 3% step mark but within the drawing test's 5%.
- **Squares:** corners within 2.7° of square, side ratio at most 1.08.

All 12 pass the drawing test's own marks. Only the medium circle has been drawn on the real board.

## Identity check, build step 2 (2026-11-27)

**Pass mark:** with every new gate at zero, logits match exactly on the step 2 tests plus 200 fixed prompts across text, voice and images, compared against stock LFM3. **PASSED.**

`attach.py` hangs three new parts on the frozen model with PyTorch forward hooks. No Liquid file or weight is touched, and each part starts switched off:
- **Side branch beside backbone layer 14,** a full-attention layer. It computes `h + α·W_out·tanh(W_in·norm(h))` with α = 0. It's the slot for the liquid layer (step 6); the tanh is a stand-in for the circuit.
- **Motor head** on the final hidden state. Its last layer is zero, so it outputs exactly 0. Step 4 trains it.
- **Body-token door:** 8 reserved spare token IDs (125,033-125,040), whose embeddings a projector replaces. It does nothing when those IDs are absent.

Each part is saved in its own file, `parts\step2_zero_parts.safetensors`.

`identity_check.py` runs 208 fixed inputs three times: A stock, B with the parts attached and switched off, C stock again.
- **The inputs:** 8 step 2 tests and 200 prompts (110 text, 10 of them in other languages; 20 board requests with tools; 40 voice clips; 30 generated images).
- **Where they're stored:** `identity\`. They were made once and are reused unchanged, the voice clips by LFM3's TTS and the images by PIL.
- **What's compared:** the raw scores at every position (exact equality), the generated tokens, and the speech codes (fixed seed).

| Check (`logs\identity_check.json`) | Result |
|---|---|
| Stock repeats itself exactly (A vs C), the floor of the check | 208/208: logits, tokens and speech codes |
| **Identity (A vs B)** | **208/208** logits, tokens and speech codes (step 2 tests 8/8, text 110/110, board requests 20/20, voice 40/40, images 30/30) |
| The switched-off parts really ran | side branch and motor head each ran 4,629 times; motor head output exactly 0.0; no reserved IDs in any input |
| Controls (the check can fail) | side-branch gate at 0.01 changed the logits on 5/5 prompts; the motor head opened gave outputs up to 0.30; a body token with two different features changed the output |
| Base weights | in-memory hash identical before and after; `model.safetensors` untouched |

The run takes about 8 minutes; `--limit 3` gives a quick probe.

What it doesn't cover:
- **Exactness was shown in one process, one prompt at a time,** in bf16 on this GPU with default (non-deterministic-mode) settings. Batches, other processes and other drivers weren't tested.
- **Inserting body or memory tokens changes the input itself.** No switch-off can make that identical; steps 4 and 5 test it against floors and ceilings.
- **Re-run this check whenever a part changes.** For example, when the real circuit replaces the tanh stand-in in step 6. It's the regression suite's first item.

## Ear test, build step 3 (2026-11-27)

**Pass mark:** a linear probe on the frozen audio encoder reads line 1's duty and line 2's rate from held-out recordings with R² of 0.9 or more. The floor is the probe on shuffled labels; the ceiling is `listen.py`'s own measurements. **PASSED.**

**The recordings** come from `hybrid-circuit-model\hil\ear_record.py`. W1 plays on the real board while the blue LINE IN records at 48 kHz, as in `run listen`:
- **Levels:** each one is held for 4 s, then moved by 1-2 random commands, within the trained range (line 1 ±2 steps, line 2 ±4).
- **Sessions:** three of 4 minutes each, seeds 1-3, saved in `runs\ear\s1..s3`. In all three, 100% of the circuit's edges were found on both real lines, with no recording gaps and 1,000 frames/s.
- **The bridge had to be reloaded first** (`run prog`), since the board had lost its design overnight.

**The analysis**, `ear_test.py --train s1 s2 --test s3`, was run once on the held-out session:
- **Windows:** 2 s each, inside the holds, starting 1 s after the last command; 118 per session.
- **Labels:** the circuit's own duty and rate in each window.
- **Features:** each line's channel (left for line 1, right for line 2) through LFM3's feature extractor, the frozen audio encoder and the projector, which is what LFM3 hears. They're pooled over the window as mean and spread (4,096 numbers).
- **Probe:** ridge regression. Its one setting was chosen on s1 and s2 only, each predicting the other. The setting's search range was widened once, after a dry run on simulated sessions, before any real data was recorded.

| `logs\ear_test.json`, held-out session s3 | Line 1 duty | Line 2 rate |
|---|---|---|
| **Encoder probe** | **R² 0.986** (mean error 0.54 duty points) | **R² 0.948** (mean error 0.33 Hz) |
| Training sessions, each predicting the other | 0.979 | 0.977 |
| Floor: shuffled labels | −0.05 | −0.58 |
| Ceiling: `listen.py`'s measurement of the same audio | 0.997 | 1.000 |
| Plain log-mel spectrogram, same probe (no encoder) | 0.999 | 0.997 |
| Range covered | 27.6-49.8% | 5.4-15.7 Hz |

**What it means:**
- **LFM3's own ear hears its body's lines,** with no new weights beyond a linear readout.
- **The encoder still loses some precision.** The spectrogram it starts from reads the lines better, most clearly for line 2's rate. For step 4 (body tokens), a small encoder of its own working from these signals, or from `listen.py`'s measured duty and rate, may beat routing them through the speech encoder. That's a one-variable test worth running there.

**Caveats:**
- **One held-out session.** Its windows overlap by 1.5 s, so they aren't independent.
- **Rate was extrapolated.** s3 reached 15.7 Hz, above the training sessions' highest (12.7 Hz).
- **Each line was heard on its own channel.** A mixed mono feed wasn't tested.
- **Simulated dry runs** are in `logs\ear_test_sim.json` (`runs\ear\sim_*`). They only checked the pipeline: the simulated line-in is far cleaner than the real one.

## Body and motor, build step 4 (2026-11-27)

### 4a, the body sense: PASSED
**Pass mark:** LFM3 answers questions about its lines correctly 95% of the time on held-out sessions.

**How it works** (`body.py`, `body_train.py`):
- **The snapshot:** each line's measured level and resting level, encoded as 32 numbers.
- **The encoder:** a small trained encoder turns the snapshot into 2 tokens on the reserved IDs. LFM3 is frozen; only the encoder trained.
- **Training:** 1,200 steps on synthetic readings carrying the line-in's measured error. No real recording was used for training.
- **Development checks:** real sessions s1 and s2 (100% from step 900; that checkpoint is `parts\body_encoder.safetensors`).

**The questions:**
- Brighter, dimmer or about the same as rest? (Line 2: faster, slower or about the same.)
- Line 1's duty (counts as right within 1.5 points).
- Line 2's rate (right within 7%).
- Which line is further from rest?

The labels are the circuit's own values. Cases within a hair of a boundary were left out.

| Held-out real session s3 (59 readings, 275 questions; `logs\body_test_s3.json`) | Overall | Brighter/dimmer | Faster/slower | Duty | Rate | Which line |
|---|---|---|---|---|---|---|
| **Body tokens** | **100%** | 100% | 100% | 100% | 100% | 100% |
| Body tokens, a phrasing never trained on | 99.6% | 98.2% | 100% | 100% | 100% | 100% |
| Floor: no body tokens | 20% | 7% | 16% | 0% | 25% | 63% |
| Ceiling: the same readings written as text, frozen LFM3 | 72% | 90% | 16% | 100% | 100% | 47% |

**What the ceiling shows:** frozen LFM3 reads written numbers correctly, but often gets the comparisons wrong (faster or slower than rest, which line is further). The trained body tokens carry the comparison already made.

**Caveats:**
- **Only these five kinds of question were trained and tested.**
- **The held-out test ran twice.** The first run's results were lost to a JSON bug before anyone saw them; the re-run is the same deterministic evaluation.

### 4b, the motor head (in progress)
**How it works** (`motor_train.py`; environment and demonstrations in `hybrid-circuit-model\hil\motor_demo.py`):
- **The sequence:** the request ("Draw a medium circle.") opens LFM3's reply, then one body token per tick follows. Each token carries cursor position and speed, the lines' levels, and each line's last command. The shape is never in the features.
- **The head** reads LFM3's final hidden state at every body token and picks one of 7 actions: wait, the four commands, rest (new zero, i.e. lifting the mouse), or done. LFM3 is frozen; only the motor encoder and head train.
- **The environment** is everything else from `run draw`: the circuit, the line-in measurement, and the cursor moving with the lines.

**Version 1 (160 ms ticks, copying the original pen holder): failed.**
- It agreed with the pen holder on 97.6% of held-out demonstration ticks, but in closed loop only 3 of 12 development episodes passed (circles 3 of 6, squares 0 of 6).
- **Why:** copied timing errors compounded, and 160 ms ticks are too coarse for squares. The pen holder's own rules, forced onto 160 ms ticks, also fail squares.
- Kept in `parts\v1_160ms`, `logs\v1_160ms`, `runs\motor\v1_160ms`.

**Version 2 (80 ms ticks, the speech-frame clock).**
- **The teacher:** the pen holder's rules acting on the same ticks, with a minimum gap of 0.32 s (it uses 0.35 s). That teacher passes 215 of 240 demonstrations; the original passes 234 of 240.
- **The policy** caches LFM3's state, so each tick costs 38 ms, inside the 80 ms budget.
- **Copying:** 97.7% of held-out teacher actions matched exactly.
- **Closed loop, the same 12 development episodes: 10 of 12** (circles 5 of 6, squares 5 of 6; both medium shapes passed at 0 and 0.1 s delay). The original pen holder gets 11 of 12 on them.

**DAgger in simulation** (`motor_train.py dagger`, `logs\motor_dagger.json`):
- **How it ran:** three rounds of 48 fresh episodes. The head drove, with the teacher mixed in at β 0.5, then 0.25, then 0, and the teacher labelled every tick from the state the head actually reached.
- **The last round** was the head alone (the round-1 model) on 48 new seeds: **48 of 48 passed**.
- **The final model** passed 11 of 12 development episodes (circles 6 of 6, squares 5 of 6), level with the original pen holder.

**Held-out simulated test, run once** (`logs\motor_sim_test.json`, seeds 9500+):

| Held-out test | Circles | Squares | All |
|---|---|---|---|
| Motor head | 5/6 | 5/6 | **10/12** |
| Original pen holder | 6/6 | 5/6 | 11/12 |

The head's miss was a medium circle at zero delay: gap 5.4% and spread 10.2%, against marks of 5% and 10%. The large square at zero delay failed for both.

**Real board, first attempts (both failed):**
- **LFM3 in a thread** of the board-loop process (`logs\motor_real_thread_attempt.json`):
  - The 1 kHz loop's timing spin holds Python's interpreter lock, so LFM3 crawled, ticks were dropped, and the loop stalled up to 86 ms (the watchdog is 50 ms).
  - Circle: 60 s and never closed. Square: stopped after 5 commands.
- **LFM3 in its own process** (`ProcessPolicy`; `logs\motor_real_process_sim_only.json`):
  - The loop was healthy (worst lag 2 ms; every tick answered; 30 ms median per decision).
  - **Both shapes still failed:** the circle closed (gap 3.9%) but had a 15% radius spread; the square found only 3 corners.
  - This is a genuine simulation-to-real gap.

**DAgger on the real board: failed** (`logs\motor_real_real_r0.json`, `_real_r1.json`, `_eval_r1.json`; data in `runs\motor\real_r0/1.npz`).

| Real board, medium shapes | Circles | Squares |
|---|---|---|
| Round 0: head, with the pen holder taking half the ticks | 2/4 | 0/4 |
| Round 1: head, with the pen holder taking a quarter | 2/4 | 1/4 |
| **Head alone, after fine-tuning on the 16 real episodes (weighted 8×)** | **0/2** | **0/2** |

The loop stayed healthy throughout (worst lag 3 ms; 30 ms median per decision).

**The reading:** a head that has to remember each shape's geometry, and infer its own progress from the cursor history, doesn't carry over to the real lines, and 16 real episodes didn't fix it. The pen holder still draws both shapes on the real board. The models are kept as `parts\motor_head_dagger_sim.safetensors` (simulation-only DAgger, 10/12 held-out in simulation) and `motor_head_real_r0/r1`.

**Next (27 Nov):** replace the shape-remembering head with a general drawing hand. Its body tokens carry the next points of the stroke to follow, so it only has to steer, and LFM3 plans what to draw.

## Known limits

- **Speed.** Text runs at about 15 tokens/s, and a spoken reply takes about as long to make as to play, before playback starts. Two reasons:
  - LFM3's convolution layers use the slow PyTorch fallback: there is no Triton or `causal_conv1d` on Windows here.
  - The app waits for the whole reply before playing it. Streaming playback (the model has an `audio_streamer`) would start speech within about a second.
- **No video input.** torchcodec can't find FFmpeg, so audio files load through librosa instead (fine). Video would need FFmpeg's shared DLLs.
- **Noisy warnings.** Liquid's code prints `past_key_values is deprecated` FutureWarnings with this transformers. The code says that support is removed in **transformers 5.40**, so keep transformers below 5.40 until Liquid updates the checkpoint (`requirements.lock.txt` pins 5.24.1).
- **Voices.** English voice output is British or American; there is no Australian voice. The licence is LFM Open v1.0 (free for commercial use below US$10M a year; keep the notices).
