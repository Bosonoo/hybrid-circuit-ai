# COMMONROOM • can the same circuit answer, write and return to a request?

## Decision before generation

A destination answer can be right while the underlying language model is poor. Test what the new [BROADLOOM](BROADLOOM.md) mixer actually enables in a continuing dialogue before treating successful two-link tasks as a conversational advance. Provide a local direct-text console for exercising a single frozen candidate. No screen access, OS input, shell, hosted services, uploads, retrieval or transcript memory. This is a research trial. No release or publicity decision.

Use the prior-evidence arm on each of the three original starts. Never choose a seed from the results. Keep a separate writer-only control and a copy whose second read is unavailable only on the location answer. Use identical owner messages. The ordinary candidate and the one-read intervention branch from the same numerical state. Each subsequent step uses only the system's own previous response and the new user message. The one-read intervention tests a mechanism. No replacement answer is supplied.

At each start generate twelve fresh worlds with four assignments each. Vary the person who carries an object and the destination. Ask to wait, ask for the holder and the implied destination, ask for a story using those earlier facts without repeating either answer, ask a question requiring the other association and explicitly prohibit one final response. Keep even failed replies and unfinished stories. Score all 48 histories per arm, including both changes of fact. Reuse known wording on the first factual turns to isolate transfer. The story request is new to this course. Hold out the entire story family from training and include details absent from the current assignment question. Keep the first 12 pieces for each short answer and up to 384 for the story. A length cap never inserts a stop or the missing word.

Require at least 43/48 exact for each factual question, zero raw and applied replies when told to wait, at least 38/48 complete visits and 8/12 complete groups per start. A story must have at least 35 alphabetic words, end on its own with terminal punctuation, use the requested object and include the right person and place, without substituting the other person or place or looping on a four-word phrase three times. Report mention and text checks separately. This is a mechanical consistency screen. Even a pass would need an independent judgement of what happened, coherence and originality. Require five additional complete stories over writer and over first-only on each start to support transfer from reasoning. Keep old visits and the earlier full gate separate.

Repeat in a fresh process and reverse batch order. In a separate direct-text fixture split before the story, save and reload one synthetic state and compare every later output with the continuous result. A console must also run with no active peer examples and without supplying activity labels. Its wording can come only from output pieces, with terminal controls escaped. Disable persistence for arbitrary user text by default. A bootstrap from an already verified parent and mixing checkpoint must reproduce their parameter and vocabulary digests. Bound every evaluation at four hours, 6.5 GiB allocated, <86 C and >17 GiB free on the experiment drive. No paid work for this study. Keep weights and verbatim drafts private. Publishable evidence uses count tables and fingerprints.

I expect the better short answer to survive some interruptions. I expect fewer than half of the stories to retain all three facts together and do not predict a full pass. The existing writer can hear its spoken answers. Its internal word prediction does not receive the question's stored addresses directly. A failure there would motivate a selective return into the writing pathway, with an equal-cost disruption control.

## Reproduce a single-model visit

Use the local V2 Python environment with PyTorch and tokenizers, the pinned OPEN inputs and the private BROADLOOM prior fit. Set CIRCUIT_V2_HOME to the absolute TRIALS path. Run with one OpenMP, BLAS and MKL thread, CUBLAS_WORKSPACE_CONFIG set to :4096:8 and no Python optimisation. Replace N with the start. The batch checkout needs the matching prior exam and repeat. Run each command separately so that repeats always open a fresh process.

    python -I -B commonroom_cases.py
    python -I -B commonroom_model.py INPUTS TRIALS 1
    python -I -B commonroom_chat.py TRIALS --seed 1 --mode exam
    python -I -B commonroom_chat.py TRIALS --seed 1 --mode repeat
    python -I -B commonroom_run.py INPUTS TRIALS N exam
    python -I -B commonroom_run.py INPUTS TRIALS N repeat
    python -I -B commonroom_scores.py INPUTS TRIALS
    python -I -B commonroom_counts.py

The first conversational trial stores a single 210,071,953-byte checkpoint in TRIALS/v2commonroom1. The receipt signs off the exact pretraining and lesson digests, token alphabet and allowed output mask. It is for trusted local checkpoints only. The same parameters and lexical mask run on CPU with one stream. No mouse, clipboard, audio, screens, remote requests or stored conversations. The synthetic test writes only its own private record and numerical state. The optional interactive trial uses no exam state and saves no messages.

    python -I -B commonroom_chat.py TRIALS --mode demo
    python -I -B commonroom_chat.py TRIALS --mode talk

On Windows the equivalent [launcher](try_companion.ps1) takes -Trials and optionally -Python, -Seed, -Demo and -Limit. A default limit of 128 pieces bounds each reply. A stop due to this limit is reported separately. Use /clear for a fresh state and /quit to end. This trial accepts a single line with up to 52 English words. Use synthetic prompts only.

The first 140-tick single-stream repetition was exact across a restart immediately before the story. Reply computations took 7.124 s and 6.554 s respectively, excluding startup and file operations. The correct holder, implied destination and other location all came out. Both silence instructions held. The story itself was empty. This one example defeated the complete-visit requirement for that case. It cannot establish a population rate.

## First start in 48 synthetic visits

The same start was evaluated twice over each of three conditions. The joint model got every holder and implied place right and gave 47/48 correct locations on the other object after the writing request. Both required silences held in every case. Restricting the location response to the first read dropped it to **0/48** and left both the holder and subsequent other location unchanged in aggregate. Using the underlying writer for every reply gave zero on all three factual tests and 96/96 forbidden attempted replies.

All three conditions failed every complete visit. The joint model managed only 20 words across all 48 writing requests. The unaided core alone produced 529, just one qualifying draft by length, ending and repetition, and no consistent stories. All cases are retained. [Summary](metrics/commonroom_summary_001.csv) · [case flags](metrics/commonroom_histories_001.csv) · [writing audit](SHUTTLE.md). This is a first seed. There is no evidence here of improved prose quality.

### All three starts • 432 frozen histories

The [joint fits](metrics/commonroom_summary_001.csv) gave the right holder and destination 48 / 48 / 48 times each, and the other location 47 / 47 / 48 times out of 48 after the writing request. The first propagation alone left holder and other destination totals unchanged and eliminated all 144 initial destination successes. There were no unwanted proposals from the joint fits. The writer control spoke on every one of 96 prohibited turns per seed. It produced 529 / 326 / 856 words over 48 stories against 20 / 0 / 20 in the joint case. No arm delivered a complete visit on any start. Well preserved facts and silence did not make the language path usable. See [SHUTTLE](SHUTTLE.md) for a path-specific measurement and [BROCADE](BROCADE.md) for a different connected model.
