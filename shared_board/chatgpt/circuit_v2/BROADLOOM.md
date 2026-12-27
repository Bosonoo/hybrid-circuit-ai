# BROADLOOM • using a remembered fact only when it is relevant

## Decision before any fitting

The [LOOM](LOOM.md) mixer can remember a person and a place while failing to use both. The choice between an ordinary reply, silence and retrieving an answer is computed entirely from the current question. Two word-for-word identical questions after different stories have identical choice currents, even when the owner says to answer only if the relevant object was mentioned. The old circuit has its own history, but that history cannot affect this choice in LOOM. On start 1 the original 25/192 complete earlier conversations became 17. This motivates a controlled test of whether reading the stored evidence can affect that decision.

Use the same frozen 52,464,160 OPEN parameters, one live state, one step through every incoming and emitted piece, and the same 64 × 256 extra association matrix. Add a small, initially neutral modulation of the four existing decision currents. Evidence comes from strength and agreement of the current question with the memory. Use **prior** for the real trial. The **current** control has the same trainable coefficients and operations, taking these values from the question's own proposed deposit. It can still answer from the genuine memory. This control lacks the particular information needed to select based on the previous account. Compare against [LOOMR](LOOMR.md) as well. Never provide an object index, labelled fact, question type, presence bit, turn count, correct location, list of candidate words or solver at test.

Both arms see a common broader course. Add different phrases, both orders, quiet interruptions, ordinary requests and conditional questions with a matching negative from a world missing the requested fact. Teach the same depth and three-way response labels as LOOMR. Earlier HELD cases and their paraphrase families remain excluded as whole sentences. Shared vocabulary and grammar are unavoidable and will be reported. Compared with LOOMR several aspects of the course change, so attribute the state contribution only to the matched within-course comparison.

## What would count

First require the original six panel and earlier-visit gates in [LOOM](LOOM.md). Report each separate part. Keep the known ablations including one pass, two passes, sham, erasure and swapping only the association matrix. Do not lower the earlier retention or silence bar. The original pooled control used fewer types of practice and is a reference here.

Add 24 new assignment groups × four reversals per start, with a separate set of names, moved objects, places and wording. Require a quiet opening, a correct holder, a genuinely quiet interruption, the correct implied place after it, a silence instruction, and a direct location without restarting, tested on the circuit's actual previous replies. Also branch from the same early state into a request marked conditional on having been told. Pair it with the identical question after a matched account with another object instead. Check whether the answer changes after exchanging **only** the association matrix. No paired information enters ordinary output. These are direct-text tests. Nothing operates an OS.

On the 96 new histories per start require ≥80 complete uninterrupted-through-interruption histories, ≥18 complete groups, ≥86 matched conditional pairs correct, ≥86 conditional pairs following the transferred evidence, zero forbidden raw and applied speech, and ≥15 percentage points more correct conditional pairs than current. Earlier skills within two points and no increase in unwanted speech are required. In addition, on the three starts together report previously correct answers lost and previous misses repaired. Retain all failures. Every mark is per start unless explicitly stated. This synthetic exercise alone cannot establish a usable general companion.

Use starts 1–3 and the same initialized mixing weights as LOOM. CPU learning for 2,048 fixed updates per arm, 48 primary examples per update and matched extra contacts. Adam 0.003, no weight decay, norm clip 1. No best-step selection. Compare the next ten steps from a fresh process at 100, and replay evaluation in a separate process and reverse order. No expansion of the writer and no remote jobs. Stop on implementation or safety failure, at 4 hours per fit or evaluation, trial storage ≤17 GiB free, CUDA ≥86 C or >6.5 GiB allocated. Reuse the existing private parents. Report the actual diversity, additional labels and controls before interpreting.

I expect the prior-state control to improve the conditional pairs by at least 15 points and practice on waiting to reduce unwanted speech. I expect some new phrasings and old requests to remain difficult. If they fail, isolate the first divergent response and whether the information remained readable. A more silent model that cannot answer does not meet this test.

## Run details

Initial influence is exactly zero on all three starts. The new 276 learned coefficients take eight summary currents and the four current decision drives through a 16-unit layer back to the four drives. Terms cover average squared bank strength, both intermediate returns, both spelling returns, initial spelling positions and agreement. No labelled location or person lookup. In the prior arm they use the past matrix. In the matched alternative they use the current proposed deposit. Each outputs through the same original vocabulary competition and the 12-piece old cap. If there is no object-specific evidence, the response label for a conditional question is silence.

A batch presents the original 48 primary examples and 12 counterfactual accounts missing the mentioned object. Every third step inserts an extra wait in all 60. Ask 48 main questions, 12 conditional questions in both histories, eight further cancellations and 12 requests for the original writer. Use the original four equal loss weights for opening silence, question routing, number of reads and spelling. Supervision on route and depth is additional. No word role, binding or output address label. In the serial test the speaker's own outputs drive the original core. One turn can still damage a subsequent one. The new 16 people, 16 objects and 16 places were absent from the new practice vocabulary, albeit some will have appeared in the original writer's pretraining. The matched negative and memory exchange here are only relevant to presence, not permission to act on a real screen.

Run the same CPU, CUDA and private path setup as [LOOM](LOOM.md). Use each start N. Independent processes are necessary for the pre and fit commands and for exam and repeat. New states and replays live under TRIALS/v2broadloom/{prior,current}/v2loomN. Input files, model state, raw texts and optimizer traces stay private. Only serial summaries, compact anonymous flags, hashes and aggregates are exported.

    python -I -B test_broadloom_public.py fixture
    python -I -B broadloom.py check INPUTS
    python -I -B broadloom.py INPUTS TRIALS pre N/prior N/current
    python -I -B broadloom.py INPUTS TRIALS fit N/prior N/current

For the two CUDA processes and the final CPU grade use the ordering below.

    python -I -B broadloom_read.py INPUTS TRIALS exam N/prior N/current
    python -I -B broadloom_read.py INPUTS TRIALS repeat N/prior N/current
    python -I -B broadloom_scores.py INPUTS TRIALS
    python -I -B test_broadloom_public.py
