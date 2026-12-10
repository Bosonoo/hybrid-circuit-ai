# Proposal: seeing the screen as a stream of changes

Written 11 December 2026, about 7 am. This is an idea, not a result. Nothing here has been run. As for every step,
the pass marks and predictions get written down before the code that could meet them.

## Where the idea comes from

The owner's notes "Neuromorphic Vision Engineering" (a conversation with another assistant, kept on the owner's
computer and not in this repository) describe two ways to turn the screen into a signal.

**1. An event-camera pixel ("silicon retina").** Each pixel works on its own, with no frames:
- it takes the logarithm of the brightness, so it reacts to relative change, as an eye does;
- a capacitor passes only changes, so a still picture gives nothing;
- two thresholds fire a "brighter" or "darker" pulse when the change since the pixel's last pulse is large
  enough; then that pixel resets.

On a computer you copy this in software. Windows reports which parts of the screen changed. Each changed pixel is
compared with the level at which it last fired, and only the crossings go out, as (time, x, y, brighter or darker).
When nothing moves, nothing is sent.

**2. The owner's own idea.** Feed every pixel in continuously. The network's job is to fold the picture into one
evolving state, a single "wave vector" that holds everything on screen.

The notes end on a mix of the two: take one full look at the start, then send only the changes. They also add a
small high-detail window where it matters, because one vector cannot hold fine detail.

## Why it fits this project

- **It is the board's own rule, on the input side.** Stay quiet below a threshold, fire above it. The same rule
  the owner wants for the output.
- **The stream experiments of 11 Dec** (pass_marks_stream.txt) show the network learns timing and silence easily
  from a continuous stream. Its weak part was holding detail.
- **The main goal needs eyes.** Mouse control and drawing need eyes on the screen.
  - Avenue A5 in RESEARCH_AVENUES.md, "drawing while seeing its own canvas", has not started.
  - The project's one pure-circuit vision test (exp3) failed its marks. Its retina had fast and slow
    photoreceptors with brighter/darker gates. At finding a moving shape it did worse than taking the centre of
    the brightness (0.241 against 0.228).

## What this project's results already say about it

- **One state vector holds the gist, not new details.** This is measured, in pass_marks_converse.txt.
  - The plain GRU (G) holds the question in its state alone. It names subjects it practised in 43–58% of answers,
    but names never-seen subjects in 0%.
  - The same network with a copy path (H) names never-seen subjects in 66–75%. The copy path is a notebook of
    recent inputs it can look back at.
  - So a "single wave vector" will hold which window is open and where things roughly are. It will lose the exact
    text and small icons.
  - The picture version of the copy path is a small high-detail window around the cursor, or a notebook of recent
    events. Plan on one from the start.
- **A screen is not an eye.** The screen is already a picture redrawn 60 (or 144) times a second.
  - Events from a screen cannot be finer in time than its refresh. Sending events saves work; it does not add
    timing detail.
  - The network's tick is 20 ms (50 a second), so the natural input is "the events that arrived during this
    tick".
- **Start small, against a floor it must beat.** exp3 failed on a 16×16 picture. The notes' code captures a full
  1080p screen. That is about 2 million pixels for a 2-million-parameter network that runs 5× slower than a GRU.

## First experiment: eyes on the cursor (made-up screen, no screen capture yet)

- **Screen:** a 64×64 grey screen with a cursor and a target square, updated every 20 ms tick.
- **Three ways in, at the same network size and the same practice.** This follows the owner's rule from the
  stream work: run both methods and compare.
  - (a) **Every pixel every tick** (the owner's idea): 4,096 numbers a tick.
  - (b) **Changes only:** brighter/darker events from the pixel model above (logarithm, thresholds, reset by one
    step so slow fades still fire).
  - (c) **One full look at the start, then changes only** (the notes' mix).
- **Comparisons:**
  - a same-size GRU, as a ceiling;
  - the centre of brightness (exp3's floor), which must be beaten.
- **Tests** (marks fixed before the code):
  - **V1, where is the cursor?** Read out every tick, while it moves and for 5 s after it stops. The stop exposes
    the weak point of "changes only": a still thing sends nothing, so the network must remember it.
  - **V2, move the cursor onto the target.** The network's own mouse output moves the cursor it sees, a closed
    loop. Score the hits within a time limit, and how direct the path is.
  - **V3, quiet.** No mouse movement while nothing on screen calls for it.
- **Then the real screen:**
  - capture with Windows' desktop duplication (the `dxcam` package, a download);
  - the same pixel model;
  - a 64×64 window around the real cursor, plus a coarse 16×16 view of the whole screen.

Rough cost: a day to write the made-up screen, the pixel model and the new input lane. About an hour of card time
per run.
