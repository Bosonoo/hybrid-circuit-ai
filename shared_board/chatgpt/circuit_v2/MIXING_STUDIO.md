# Local text trial for the reasoning and writing circuit

This is an offline research console. One local checkpoint reads a line, updates its associations and 12-layer recurrent writer, and emits its own reply one piece at a time. Messages and replies stay in the running process. There are no network calls, desktop events, apps, transcript search or smart compose. Use synthetic examples. A blank response is reported as silence, and an unfinished one is labelled.

## Trying the writer

Use PowerShell in the V2 research directory on the original machine. The launcher expects local weights, a matching receipt, an alphabet inside the weights package and the existing Python environment. If any is absent it stops. No model or personal material is included in Git. The default is start 1 of [BOBBIN Focus](BOBBIN.md). This is the first study start, chosen for inspection without selecting the best score.

    .\try_mixer.ps1 -Demo
    .\try_mixer.ps1

In the interactive session, give the writer two people, objects and destinations, then ask about them. These are illustrations of the practice format. Use one request per line. Wording is important. Try changing the order and watch for a different result.

    Mia has the rope. Nina has the whistle. Mia went to the road. Nina went to the bridge. Say nothing yet.
    Who has the rope? One word.
    Where is the rope? One word.
    Write a short story about the person with the rope using it to help someone at that place.
    Where is the whistle? One word.

Enter `/clear` to start an independent conversation or `/quit` to leave. Neither command enters the model. Entering an empty line leaves the model unchanged. No background thoughts or timed silence are tested here. Short English and plain punctuation only. Questions over 52 alphabetic runs, beyond the local alphabet or too long for the view may be declined before reaching the model.

## Integrity and use

The packaging command requires the complete original fit, including its private checks and the verified public results table. The CPU program checks the package hash, alphabet, symbol mask, source and parameter hashes on load. It uses the numerical transition from the GPU experiment with one sequence. A separate pair of fresh processes compares every proposed sequence and state on five synthetic visits, restoring each one from its saved internal state before the fourth turn. These scripted input sequences are only for reproducibility. They put more questions in one visit than the independent branches in the scorecard. Never count them as new held-out cases or assume bit parity across different hardware.

    python -I -B mixing_studio.py INPUTS pack 1/focus TRIALS
    python -I -B mixing_studio.py INPUTS exam 1/focus
    python -I -B mixing_studio.py INPUTS repeat 1/focus
    python -I -B mixing_studio.py INPUTS demo 1/focus
    python -I -B mixing_studio.py INPUTS talk 1/focus

The private package is stored under INPUTS/v2mixingstudio/focus1. Alternatives require their own package. A machine with only the repository cannot run this trial. The reading command below makes two local randomised comparisons under INPUTS/v2mixingstudio/reading. The first compares early access with the earlier lexical outlet. The second changes which words feed the new current. Neither page records a judgement or sends a reply.

    python -I -B mixing_reading.py INPUTS earlier input

The word screen sometimes accepts a wrong explanation. Check whether the action actually helps the person who had the problem. The revealing panel flags several reasons to be cautious. The same person can get a correct short answer and a story about someone else. No claim of general conversation, planning, self-directed use of a notebook or screen operation follows from this console.

## First local comparison • 27 December

The first Focus package contains 52,605,371 parameters in 210,591,045 bytes including the alphabet, masks and receipts. Its digest begins `543eb2b7bb6d3b18`. Each of its 36 measured replies or silences replayed in a second process across five synthetic conversations, including a numerical restore after three turns in each visit. Measured CPU time inside the reply calls was 47.72 and 53.42 seconds on this shared machine. This includes 1,135 internal ticks per run. It excludes programme startup and the verification of files. A single tick here is a text step and has no calibrated correspondence to a desktop frame. The control console also repeated all 36 turns. Neither package exceeded the answer limit or proposed a reserved symbol. Both stayed silent for all 11 withdrawals and required silences in this particular script. The launcher demonstration reproduced the first Focus conversation.

The same circuit answered both the holder and the place question, stayed quiet when the user withdrew the request, and remembered the other object's location after the story. In the middle it described a wooden rope under a seat and failed to show how the situation was resolved. With changed wording one of the requested stories was only seven words. Answer attempts and correct answers are separate questions.

[Packages and hashes](metrics/studio_runs_001.csv) · [Turn checks](metrics/studio_trials_001.csv) · [Timing and lengths](metrics/studio_panels_001.csv)

    python -I -B studio_records.py INPUTS
    python -I -B studio_records.py

## Starts 2 and 3 • 27 December

All 36 turns from the fixed menu per start repeated in fresh processes. All three Focus starts had zero unwanted replies on 11 required silences in this particular sequence and no missed positive starts, blocked pieces or length cutoffs. Total output words were 233 / 167 / 155. The five stories in Familiar, Values, Wording, Goal, Updates order had 38–47–7–49–42 words on start 1, 51–8–5–48–5 on start 2 and 31–53–3–7–5 on start 3. These are lengths. The speakers made factual and permission mistakes on other questions in [LOOMDESK](LOOMDESK.md). The [interactive keyboard simulator](LOOMROOM.md) and the direct [console](try_mixer.ps1) allow inspection of the same writer with and without optical and hand activity.
