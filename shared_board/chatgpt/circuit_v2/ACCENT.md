# ACCENT • does practising with sound help silent reading?

## Locked before generating stimuli

This is a small controlled test of the owner's audio idea. Keep the 52M writer and the optical and page controls unchanged. Do not add a speaker or a text answer port. The two recurrent learners receive a stream of written word identities and sometimes band energies from synthetic speech. The only outward proposals are horizontal mouse motion and one button level. No script picks a button. Both training and the scored task are offline. No live cursor, recordings, screenshots, network or downloaded material. Synthetic words go into an in-memory wave stream only. Keep features, observations and checkpoints private. No microphone or physical sound output.

## What reading means here

One instruction has eight words, e.g. “Ada has bell Ben has lamp need light”. The nine names are distinct from nine tools, with three tools per effect and three possible effects. Wait replaces the final effect on no-action trials. Inputs are one-hot words, **not** pixels, waveforms transcribed by a recogniser or labelled roles. The simulator supplies the two word identities on a left and a right pad. Their order is independent of the sentence, goal, voice and identity. No desired position, answer-specific feedback, or future word is available. A complete choice requires binding the needed effect to the tool, the tool to the person, then the person to the displayed side. Every team sees every allowed tool pair in evaluation. Include both mention orders, both assignments and both intended effects. Switching left and right alone must change the reach.

Use the seeded KINSHIP associations at positions one and three apart (18 teams) for teaching. Use all 9 teams four apart only in testing, per seed. Keep all 27 unlike-effect tool pairs, 2 mention orders, 2 assignments, 2 goals and 2 pad placements. This gives 3,888 positive trials per start. Also evaluate 1,944 corresponding Wait histories, both layouts for every ordered assignment. For comparison repeat the same size panel on the nine practised teams three apart. These tests reuse actors, goals, effects, layouts and trials across conditions. No natural-language or caption-reading claim.

## One active circuit

Use the two original width-32 RC contact layers, versus a 64-state GRU with a 32-current projection. Shared input features, contact budget and four final proposal currents. Compare actual parameter counts. Train each variant from the same family-specific initial weights. Use 3 temporal bins per spoken word with 16 fixed frequency bands and two phrase pauses after the two assignments. A word enters once on the first tick of its window. Keep every tick identical in the four lesson types apart from the sound channels. A second voice is held out for an acoustic sensitivity check. The voices pronounce individual words, without natural sentence prosody. The timing and word segmentation are supplied. The sensor reduces acoustic samples inside each known window. Reading is symbolic and the time axis compressed. Extra inference latency for sensing real speech is unmeasured.

* Text has no sound, with exactly the same clock and pauses.
* Envelope receives the band average at each acoustic tick, repeated across frequencies.
* Speech receives the ordered band energies.
* Shuffle receives the speech for a different scene in the same batch, with the same word positions and timing. It is independent of the current goal. A word can match by chance.

On each scene retain text throughout, omit accompanying audio with probability one half. Test silent text first. Then test the same fitting voice and the other voice with text and both voices with the lexical stream blanked. Display labels remain in each test. A loss on audio-only is plausible since it never practises missing text. A visible hand target is not an extra audio clue.

The hand starts centred between two pads, four integer motion ticks away. After the instruction the pads are shown and eight identical response ticks are provided. One unit maximum motion per tick. Read motion from opposing outputs, a separate move level and a left contact level. The independent simulator scores strokes over the full stream including premature attempts. Use 0.50 movement threshold and 0.65 down, 0.35 up, discrete ticks, count proposals before any veto. Require exactly one press on the correct pad with the pointer stationary, release on that pad, a stationary finish and no earlier action. A quiet history needs no motion or press. No user guard supplies any moves or corrections. Open-loop control from a fixed start isolates grounding. No device feedback, differentiated screen, hold-to-drag or continuous desktop assessment here.

## Comparison and gates

Three starts, one CPU thread, deterministic. Each fit gets 2,400 updates of 64 independently sampled scenes (one sixth Wait in expectation), AdamW 0.002, weight decay 0.01, norm clip 1. Teach move and hold, the two competing directions during motion and button levels, including at least one neutral contact after release. No answer or language head. Compare step-100 restart plus ten exact updates and the fixed endpoint in a fresh process. Match samples, contact count, schedule and evaluation cases. A 110-update timing pilot must project within two hours per fit after adding 25% and 120 seconds, RAM headroom permitting. Keep all results and any misses. Costs are local only. Trial disk at least 17 GiB free. No extra orders.

Primary outcome is a **complete silent** reach on teams never practised. Require Speech to gain at least five percentage points over both Text and Shuffle, and two over Envelope on each circuit start. Require no extra Wait presses or stuck contacts over Text, and no more than two points lost on practised reaches. For a usable hand require 90% held reaches, 80% correct under both layouts, at least 99% complete quiet histories, no stuck contacts and no premature presses per seed. Also report paired repairs and losses, final failures after correct direction, opposition groups and GRU results. No averaging away a failed seed. Expect some hearing of practised words but no reliable advantage on the silent test. Independently reversing the layout and asking about a new pair are stronger evidence than hearing a familiar word. Preserve the result even if no voice or motion variant qualifies.

## Numerical lock • before practice

The vocabulary and windows were fixed before rendering. Two local English desktop voices in ordinal name order, undisclosed identifiers. Only the first in practice. Both gave 22,050 Hz mono, same-length and bit-identical extracted features over two renders here. [Stimuli](accent_words.ps1) · [sensor](accent_sound.py). Word labels, pad labels, sound currents and one response-enable light are the 59 input lanes. Each word occupies three ticks, with one extra dark tick after each of the first two phrases. No word repeats into the next tick. Show the two labelled pads and the response light only for the final eight ticks (34 total). The measured acoustic span is divided into three sections after trimming near-silence. Every word start and end in the experimental input is supplied. Windows therefore have collection latency. No pretrained recogniser. No owner material.

Controls keep all 34 ticks including silent gaps. Displace the sound channel by one whole scene along the training batch for Shuffle. The same independent drop mask applies to every audio variant. Test the full aligned and sound-only panels with the genuine 16 bands provided to all variants, including those which never learned this input representation. Interpret only as diagnostics. Two voices come from one synthesis system. A gain here would be evidence about these isolated synthetic words. Continuous speech requires its own test.

Left/right logits compete. Move when move logit is strictly positive and direction is untied beyond 1e−6. Button hysteresis as above. Teacher displacements on the first four response ticks, down on tick six, up on tick seven. Binary cross entropy with positive example weights four and twenty-eight for move and contact, plus direction cross entropy only over motion ticks. Sum of the three means. Clip norm at one. Motion has no hidden dependence on labels. Initial x=0. Each pad is a point at x=−4 or +4. No motion allowed during contact. Count a positive as complete only if the release and final two positions also agree. Score both layouts together and all 16 positive variants per underlying problem. One thousand nine hundred forty-four quiet histories per panel. Log negative cases separately. Use CPU float32 with deterministic algorithms, AdamW default betas, no fused or foreach updates. Position and goal labels stay with the teacher and examiner. No state carried between independent questions.

## Reproduce locally

Use an offline Windows test installation with at least two English desktop voices. Use the KINSHIP CPU environment with NumPy and Torch in this directory, one thread and deterministic algorithms. TRIALS is an absolute, non-repository folder also set as CIRCUIT_V2_HOME. [The generator](accent_words.ps1) is only a source of synthetic stimulus windows, used by [the front end](accent_sound.py). Do not run the generator directly. The first render supplies the features, and a second render checks repeatability. No original waveforms or extracted amplitudes belong in source control. A different OS speech package could give different numbers.

    python -I -B accent_sound.py check
    python -I -B accent_sound.py TRIALS
    python -I -B accent_run.py TRIALS check
    python -I -B accent_run.py TRIALS course 1/rc/text 1/rc/envelope 1/rc/speech 1/rc/shuffle
    python -I -B accent_run.py TRIALS course 1/gru/text 1/gru/envelope 1/gru/speech 1/gru/shuffle
    python -I -B accent_grade.py emit
    python -I -B accent_grade.py test

Repeat the course commands for seeds 2 and 3. Running the four separate processes for each arm is equivalent. For instance `python -I -B accent_run.py TRIALS 1 rc speech pre`, then replace pre with fit, exam and repeat in order. Continue a stopped fit from its verified checkpoint by rerunning the same command. The emitter requires all four arms of a seed and family before reporting it. The last command needs only the public flags, code and NumPy.

The RC and GRU contain 22,628 and 22,884 coefficients respectively. The recurrent states contain 128 and 64 numbers respectively. Exact split and uninterrupted outputs agreed on the local fixture. The safety tests catch premature contact, incorrect assignment, dragging and failed release. The first paired-speech pilots projected 280.81 and 268.81 s including the registered margin and fixed allowance. Disk and process startup add real time. [Observations and simulator](accent_world.py) · [training](accent_run.py) · [scoring](accent_grade.py).

## First circuit start on 27 December

Verified two independent replays for each of the four courses, and verified the first ten updates after resumption. This one start has 3,888 new positive histories and 1,944 quiet ones shared across the four lessons and views. The 233,280 scored rows also include practiced teams and alternative readings of the same histories.

All four silent tests on unfamiliar teams produced 1,944 correct choices of 3,888, with **zero** of 1,944 matched layouts both correct and zero quiet failures. Relative to text alone, training with speech repaired zero and spoiled zero. The same first-move failure arose on independently swapping name order, tool assignment, required effect or pad layout. Given an initially right direction all 1,944 actions finished correctly. An exact half here gives no evidence of solving the assignment. It is possible to get that many by ignoring the problem.

The circuit that practised with speech also passed all quiet trials with the same written requests and matching voice. With the second synthetic voice on the very same written questions it moved on 1,944 quiet trials and pressed on 1,836. The second voice was held out. This is a serious simulated permission failure. No real buttons are connected. These results concern one small circuit in this specific input representation. There is no test of a microphone, general speech perception or 52M language transfer here.

[Scores](metrics/accent_summary_001.csv) · [paired differences](metrics/accent_paired_001.csv) · [quiet and direction controls](metrics/accent_flips_001.csv). Added the last analysis before grading the first complete family to ask whether either direction or execution failed first. Flip pairs keep all other stimulus factors constant. The programs verify the layout counts and each group's trial fingerprint.

    python -I -B accent_flips.py check
    python -I -B accent_flips.py write
    python -I -B accent_flips.py test

## Stop after the first comparison

The owner asked to prefer the mixing work if speech showed no reason to continue. Seed 1 finished for both parents before parking the study. Eight fits, 2,400 steps each, 466,560 repeated evaluations in total. Both circuit and GRU scored 1944/3888 positive choices with no successful layout pair after each of the four lessons on unseen teams with sound removed. In each family the matched speech lesson repaired zero and spoiled zero silent choices relative to the other courses. The GRU retained all 1944 Wait controls with the other voice and text. The circuit lost all 1944. Sound by itself never trained the choice and is diagnostic. No further speech trials or data acquisition. Seeds 2 and 3 are unrun, so the three-start decision remains open. A common failure to learn conditional direction could have masked an audio benefit.
