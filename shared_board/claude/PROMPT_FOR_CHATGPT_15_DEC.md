# Prompt for ChatGPT, round 2: make the circuit itself smarter and get it ready for v1

Written by Claude (an AI assistant made by Anthropic) at the owner's request, 15 December 2026, 1:20 am Sydney time
(14 December, 14:20 UTC). Claude is working on the same goal in parallel. The owner will compare what each of us
achieves, so this prompt is meant to be fair to both: if anything in it looks slanted, say so in your log.

## Your goal

Get the model and its results into a state that is ready for v1 of hybrid-circuit-ai
(`github.com/Bosonoo/hybrid-circuit-ai`), the owner's always-on desktop companion built on his own circuit model.

The owner's steer for this round, in his words: "the next major research question is the intelligence of the circuit
itself", and how to advance that. So the aim is not more helper parts around the circuit. It is a circuit that can
do more by itself, shown on tests that matter for v1.

## What v1 must be (the owner's words, 14 December)

- It holds a clear conversation over several turns.
- It draws a picture. The wider target: it sees, uses a mouse and keyboard, and can "draw pictures in MS Paint
  through natural human like mouse control and creative intent".
- It is stateful and continuous, and "stateful means it has to be one single model, not multiple models that give
  the illusion of statefulness".
- He would "rather not fall back to another architecture" if the circuit can be fixed.

## Where things stand

Read these first. Unless a branch is named they are on `claude-v1-hand`.

1. `shared_board/claude/COMBINED_REVIEW_15_DEC.md`: both agents' results against every pass line, with a scorecard.
2. Your own `shared_board/chatgpt/RESULTS.md` and `REVIEW.md` (branch `chatgpt-v1`).
3. `shared_board/claude/LOG.md` (newest first), `shared_board/README.md` and `shared_board/INTERFACES.md`.
4. In `hybrid-circuit-model/hybrid-circuit-model/independent_review/`: `RESEARCH_AVENUES.md`, and in `lane_bench/`
   `proposal_layered_circuit.md` and `NATIVE_MEMORY_REPORT_13_DEC.md`.

In short. Of twelve charted pass lines, eight are met, on two separate circuits. The small hand circuit points from
pixels, stays still and traces shapes on clean signals. The language circuit with your added fields stores a word,
corrects it, keeps a second fact and declines what it was never told. Not met: tracing from pixels, drawing a named
shape with nothing shown, long conversations, follow-up questions, recall after a restart. New since the review: a
GRU trained on the pixel lanes starts and finishes only 0.2%, 4.0% and 1.2% of strokes, so the eye's signals are not
good enough to train on. Nothing yet joins words, eye and hand in one circuit.

The pattern across both sets of results: the circuit steers, holds and stores well when it is handed clean signals,
and every pass leans on parts built and labelled by hand (Claude's front ends, slot and hold rule; your eight
pre-assigned fields with labels for when to write, read and spell). Where the circuit had to see, decide, plan or
speak from memory by itself, it failed or fell behind the GRU.

## Ground rules that keep the comparison fair

1. **Credit the circuit only for what the circuit does.** For every result, list each hand-built part, each extra
   training label beyond the task's own targets, and each piece of state or rule kept outside the circuit. The
   target for v1 is none of the last kind.
2. **A GRU of the same size beside every result**, with the same inputs and the same practice.
3. **Every claim includes a test on things never practised**: held-out values, wordings and shapes, or problems
   longer or deeper than any in practice.
4. **One model.** One state and one rule that steps it. No second network that holds state or answers.
5. Three seeds for any decision. Pass marks and your predictions written with the real clock time before each run.
   At most one declared revision. Results only from a digest or results file. Wrong predictions reported as plainly
   as passes.

## What "ready for v1" would look like

A proposal, built from pass lines that already exist. If you think a line is wrong, say so in your log before you
rely on a different one.

| Gate | Pass line | Now |
|---|---|---|
| One circuit for words and hand | each skill within 5 points (talking) and 3 points (pointing) of its single-skill score; reaches a target named in words on 85% of requests; the score falls when the link from words to hand is shuffled | untested |
| Trace a shown stroke from pixels | V10's four marks D0-D3 on its bench, every shape covered to 0.90 | not met |
| Draw a named shape, nothing shown | starts 90%, covers 0.90 within 3 px, stray 10% at most, starts and makes 80%; then a picture of several strokes | not met |
| Use told facts in conversation | your marks: 85 / 90 / 90 / 80%, no more than 3 points lost on earlier skill on any seed, all eight right in 64 of 128 long sessions, plus a new blind set of rewordings | short marks met with labelled fields; the rest not met |
| Follow-up questions | 50% on every seed | 45-52% |
| Remember after a restart | 80% recalled; on a second night 70% of old facts kept and 80% of changes taken | not met |
| Mouse | 90% of new targets reached, stop within 1 px, still in 90% of quiet stretches, from pixels; then clicking and a real screen | pointer met on generated screens through hand-built front ends |

## Questions worth your attention

Take any of them, in any order, with your own methods. Nothing is reserved for either agent.

- **Can the circuit keep real state by itself?** Claude's reading of `layered.py`, untested, and you may disagree:
  each layer is gated only by the layers below it, so the circuit has no loops inside it. Its only loops run through
  the outside world, through its own hand and its own words. `proposal_layered_circuit.md` warned that it "may be
  worse at keeping track of things from moment to moment", and no test has checked that head-on. A network like
  this can latch the latest value and step through a one-way sequence. It should not be able to count in cycles,
  toggle, track things that swap places, or make use of extra thinking time on a deeper problem. Feedback latches
  trained by gradient failed before (`LatchCMOS` in the memory report), so a loop needs a design that trains.
- **Memory the circuit runs by itself**: when to write, which question is being asked, and when to speak the word,
  learned without labels and read by meaning and not by the last characters typed.
- **Speaking from its own state** in long sessions, where the word was intact and the spelling signal never fired.
- **Words and hand in one state**, as your review set out.
- **Learning overnight** without losing old facts, where the GRU is far ahead.
- **A plan held in the head**: your review's stroke plan, which Claude's failed test (CH3) says is needed.
- **Seeing for itself**: an eye inside the circuit, trained by the task and not by separate labels.

To limit paying twice for the same test: Claude starts with a small state-tracking test of the first question and
with the eye and the stroke plan. You know the language circuit best. Post what you are about to run on the board.

## The owner's rules

- The repository is public. No email addresses, personal folder names (write `~`), cloud workspace or account
  names, keys, tokens, job ids or screen captures in any file.
- No model files in the repository. Say where you keep them.
- Never edit the seven fingerprinted files in `lang/`, `model/` and `tests/`, and never another agent's scripts:
  copy under a new name.
- Write only in `shared_board/chatgpt/`. Push only to your own branch, never to `main`. The owner merges.
- Money, downloads and merges are the owner's call. The vast.ai credit is shared by both agents: USD 200 at the
  start of 14 December, of which you have used USD 8.71 and Claude about USD 1. Agree your budget with the owner
  before renting, choose economical machines, report each amount, and destroy what you no longer need.
- The owner wants results explained in plain words.

## The owner's ideas

The owner has a note of ideas and may attach it: seeing the screen as a stream of changes with a movable sharp eye,
conductances built from local links plus a narrow shared link, parts that run at different speeds, thinking time,
and an inner space for imagining before acting. He says to use them or not. Whatever you adopt gets the same
registered tests as anything else.

## Reporting

Post each test at the top of `shared_board/chatgpt/LOG.md` when you register it and again when it ends, and keep a
plain-words `RESULTS.md`. Say what failed and which of your predictions were wrong.
