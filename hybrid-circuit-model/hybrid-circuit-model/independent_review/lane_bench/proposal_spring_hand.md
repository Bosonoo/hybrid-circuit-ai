# Proposal: the mouse controller, four pull lines and a spring hand, tested against speed control (11 December 2026, 1:38 pm)

Status: **proposal only, not approved to run.** The owner asked for it to be written up.

- When: after the vision GRU's seeds 2 and 3 are reported. The order among the waiting proposals is the owner's to
  set. Part A is cheap and can share the card with Circuit Pointer v1 (`proposal_circuit_pointer.md`) if the
  five-job limit allows.
- Before any code: copy the marks and predictions below into a new `pass_marks_spring_hand.txt`, time-stamped, as
  usual.

## The question

How should the model's output lines move the cursor so that movement is natural and drawing is graceful?

- **Every pointer test so far uses speed control.** The network's output sets the cursor's velocity, the way a
  joystick does. The Pico bridge (`pico/code.py`, never run) does the same: each line's distance from rest sets x or
  y speed.
- **The vision bench's teacher moves like a robot.** Its velocity is 0.25 × the distance left, capped at 2.5 pixels a
  tick. So every reach leaps off at full speed and then slows down exponentially.
  - The bench's simulated person moves along a minimum-jerk path (10s³ − 15s⁴ + 6s⁵): speed starts at zero, swells
    and fades. That is the bell-shaped speed of human reaches (Flash and Hogan, 1985).
  - The network learns the teacher, not the person.
- **Speed control is the weaker form for pointing and drawing.** People point faster with a mouse (position) than with
  a joystick (speed) (Card, English and Burr, 1978). Under speed control, any error on a line becomes a creep that adds
  up, which is why the board drawing loop has to calibrate resting levels.

**The proposal: a spring hand.** The model sets *where the hand is pulled* and *how firmly*, and the hand's
springiness produces the motion. Two lines of thought support it:
- the equilibrium-point idea of how the nervous system moves limbs (Feldman; Bizzi);
- impedance control (Hogan, 1985).

Both are influential and still debated.

## The controller

### Lines

| Line | Carries | Quiet means |
|---|---|---|
| R, L, U, D | how hard the hand is pulled right, left, up, down (0 to 1) | below 0.05 counts as 0 |
| Pen / left button | held or not (the bridge's GP14 line) | not held |
| Right button | later, if needed | not held |
| Arm switch | the owner's switch: nothing moves unless it is closed (GP15) | — |
| Pressure | later, for stroke width | — |

### The spring hand (fixed, not trained, like a body)

Two stages for each axis, shown here for x on a screen of width W (32 on the bench).

- **Stage 1, the pull point x₁:** dx₁/dt = K·[R·(W−1 − x₁) + L·(0 − x₁)], with K = 50 per second.
  - This is the circuit's own node equation, with R as the up-link and L as the down-link. Stage 1 settles where the
    pulls balance, b = (W−1)·R/(R+L), at a rate set by the total pull, f = K·(R+L).
  - Balance sets *where*; total sets *how firmly*.
  - When all lines are quiet, x₁ holds its value, like an arm resting on a table.
- **Stage 2, the cursor x₂:** dx₂/dt = k₂·(x₁ − x₂), with k₂ = 25 per second (a 40 ms lag).
  - This second stage makes speed start at zero, swell and fade.
- **Stepping:** exact exponential steps, 4 per 20 ms tick. Cursor movement is capped at 2.5 pixels a tick, as for
  speed control.
- **While the simulated person moves the cursor:** both stages follow it, and the network's lines are ignored.

### Where the hand lives

- **In practice and tests:** in the simulated world, as fixed equations.
- **For the live demo**, one of two options, chosen when the demo is approved:
  - **On the board:** four fixed nodes. The Pico reads the hand's x and y as two voltages and moves the cursor to
    follow them within a canvas of about 400 × 400 pixels. This leaves its third analog input free for pressure.
  - **In the Pico's code:** the four pull lines are sent as pulse rates, counted at 125 Hz on ordinary pins.
- **Four voltage lines do not fit on the Pico directly.** It has only three free analog inputs (GP26 to GP28).
- **Crossing the whole screen:** the hand lifts and re-centres like a real mouse, or the Pico reports an absolute
  position. This is decided later.
- `pico/code.py` is not changed by this proposal.

## Part A: the controller test (GRU, the vision bench)

The GRU is used here as a fast instrument for the controller question. Part B asks the same question of the circuit.

### Arms (the event GRU, H = 384, the same practice: 3,000 updates of 32 × 512 with DAgger rising to 0.8)

- **S:** speed control with the existing teacher. These are the existing event-GRU DAgger runs, seeds 1 to 3. They
  are not retrained; their saved networks are re-tested with the new movement measures.
- **S-mj:** speed control with a minimum-jerk teacher.
  - The teacher plans a fifth-order path from the cursor's current position and velocity to rest on the target.
    The path takes 0.15 s + 0.1 s × log₂(1 + D/4) for distance D in pixels (a Fitts-style rule for the 4-pixel
    target), stretched if its peak speed would exceed 2.5 pixels a tick.
  - It is re-planned every tick. If a push leaves too little time for the remaining distance, the end time moves
    later.
  - The teacher's answer is the path's velocity for the next tick.
  - This arm separates the teacher's shape from the controller's form.
- **H:** the spring hand, with the same minimum-jerk plan.
  - The teacher works out the lines that make the hand follow the plan, by inverse dynamics:
    1. x₁ = x₂ + x₂′/k₂;
    2. b = x₁ + x₁′/f, with f = K (total pull 1) while reaching;
    3. R = b/(W−1) and L = 1 − R, clipped to 0..1.
  - At the end of a reach, the lines go quiet and the hand holds.
  - Head: an "active" output (the move logit's twin: when it is off, all lines are 0), four line values (0 to 1,
    through a sigmoid) and the position estimate (unchanged).
  - Loss: active + 4 × lines (squared error) + 4 × position.

### Measures (closed loop from blank, 200 test streams of 30 s, as the bench)

- **The bench's marks:** V1, V2, V2s and V3.
  - For H, "says move" means the active output is on.
- **Bell score:** each reach's speed, resampled to 50 points and scaled to its peak, correlated with the minimum-jerk
  speed shape. The mean over reaches is reported.
- **Leap:** mean speed over the first 60 ms of motion as a share of peak speed. About 0.1 for a 0.4 s minimum-jerk
  reach; near 1 for the existing teacher.
- **Smoothness:** dimensionless jerk, the integral of jerk² × duration⁵ / distance². Lower is smoother.
- **Noise test:** noise added to the network's outputs every tick, at 1%, 2% and 5% of each output's full range.
  - Velocity: range 5 pixels a tick.
  - Lines: range 1.
  - Reported: V2 and smoothness at each level.
- **Offset test:** a constant 2% offset added to every output. Reported: cursor drift in stretches with no target.
- **Also reported:** time to a hit, path straightness and time per update.

### Marks

- **H0 (the hand can be driven):** the teacher alone, driving the spring hand in closed loop, reaches V2 ≥ 98% with a
  bell score ≥ 0.95. The S-mj teacher must pass the same. If either teacher fails, Part A stops and the teacher is
  fixed first. That counts as a selftest, not the declared revision.
- **H1 (the spring hand points as well):** arm H passes the marks the event GRU passed, on all three seeds:
  - V2 ≥ 90%;
  - V1 after stop ≤ 1.0 pixel;
  - V3 ≥ 90%.
- **H2 (smoother on noisy lines):** at 2% output noise, on every seed:
  - arm H's dimensionless jerk is at most half of arm S-mj's;
  - arm H's V2 stays ≥ 85%.

### Predictions (chance of passing)

- H0: 90%.
- H1: 70%.
- H2: 80%. Two smoothing stages filter noise by construction; the open question is whether pointing survives it.
- Reported only: in clean conditions, H's bell score beats S-mj's by 0.05 or more: 35%. A network can learn a smooth
  speed curve under speed control too, if taught one. S-mj's bell score beats S's by 0.2 or more: 85%.

**One declared revision:** if H1 fails because the hand lags (reaches time out at 3 s), double the hand's firmness
(K = 100 per second). Nothing else changes.

## Part B: the spring hand on the circuit (after Part A passes H0 and H1)

- **Arm CH:** Circuit Pointer v1's network, unchanged except for its head. Its 10 output points are read as:
  - 1 pair for active;
  - 4 single points for R, L, U and D (voltage mapped to 0..1);
  - 2 pairs for the position estimate.
- **Practice:** the H teacher; the same practice as Circuit Pointer v1. Three seeds; seed 1 first.
- **Marks:**
  - CH1: Circuit Pointer v1's CP1 marks on all three seeds.
  - CH2: H2's smoothness mark against Circuit Pointer v1's speed arm, at 2% noise.
- **Predictions:** CH1 35% (the same as CP1); CH2 70%.
- **A hypothesis, reported:** with the spring hand, reaching becomes mostly "aim at the target, a little ahead early
  on". That may be easier for the circuit than setting a velocity every tick. If CH passes where Circuit Pointer v1
  fails, the write-up says so. It also says that the hand does part of the work by design, so a pass with a spring
  hand is a different claim from a pass with speed control.
- **The declared revision** is Circuit Pointer v1's: 6,000 updates if V2 lands between 50% and 90% with the loss still
  falling.

## Part C: drawing (later, with `proposal_crossing.md` stage 1)

When the crossing test runs, draw with both forms, speed and spring hand. Marks are written then.

- **Human curve speed:** human drawing follows a known rule, speed ∝ curvature^(−1/3) (the two-thirds power law;
  Lacquaniti, Terzuolo and Viviani, 1983).
  - Report the exponent fitted to each arm's strokes and to Quick, Draw!'s timed human strokes.
  - The spring hand alone does not produce this rule, so it has to be learned from human paths.
- **The owner's judgment:** a sheet of drawings from each form.
- **Pressure (stroke width) stays later.** For drawing apps to see it, the Pico would have to present itself as a pen
  tablet rather than a mouse. That is probably possible with a custom USB device description, but untested.

## Cost

- **Part A:** six new GRU runs (S-mj and H, three seeds each), each about as long as the event GRU's DAgger runs,
  plus re-testing S's three saved networks.
- **Part B:** about a day a seed, as Circuit Pointer v1.
- Everything runs on the PC's own card, at no cost. All runs count toward the card's limit of five jobs.

## Code plan

- A new `vision_hand.py`, importing `vision.py` unchanged. It adds:
  - the minimum-jerk teacher;
  - the spring hand;
  - arm H's head and loss;
  - the new measures;
  - the noise and offset tests.
- Part B adds a head option to `vision_circuit.py` (Circuit Pointer v1's file).
- **Selftest first:**
  - `vision.py check` still passes;
  - with all lines quiet, the hand holds still for 10 s;
  - R = L gives the screen's centre;
  - R alone drives stage 1 towards the right edge at rate K·R;
  - with no noise, the inverse-dynamics teacher drives the hand along the planned path to within 0.2 pixels;
  - the minimum-jerk plan scores a bell score of 1.0 and a leap of about 0.1 for a 0.4 s reach;
  - the existing teacher's reaches score a leap near 1;
  - H0;
  - time per update for each arm.
- Networks are kept beside the repository, in `~/Documents/data/vision`, never in it.
