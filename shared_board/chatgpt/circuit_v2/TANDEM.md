# TANDEM • identical lessons for two fresh writers

## Before training

The [FORESTAGE](FORESTAGE.md) comparison changes the physical lessons within a pretrained electrical companion. Its 640-update writers struggled on new requests. [BACKLOT](BACKLOT.md) gives both more practice, on the same courses. A second question deserves a direct control. Does the content of these lessons by itself let a fresh writer infer a suitable action and preserve a prior account? The side conversation suggested a causal Transformer as a point of comparison. No Transformer serves as a component, teacher or answer source for the companion.

**Scope.** This comparison starts two fresh models, without inherited weights, dialogue or task training. The existing shared tokenizer has prior exposure. Reuse the 640 identical eight-history updates per course in FORESTAGE. Keep every prompt, full resulting history, padding width, grounded answer fragment and time of supervision. Both systems receive pieces alone. Supervising a letter does not supply a role or class. No marked positions, mode, template, associations, masks describing the right answer, page retrieval, external language model, direct plan, oracle prefix in free generation, or auxiliary teacher. The two courses are Compact (24 situations) and Broad (192). Train all four combinations in start 1. Use starts 2 and 3 when feasible. Each receives 480 physical lessons in 5,120 total histories. Match the prior exposure of the two new systems to each other. Their results cannot measure the effect of replacing the backbone in the full pretrained companion.

### Controls

* Rail uses [book_cell.Rail](book_cell.py) at the original large setting, 12 layers × 640. Its live state is 15,360 real values per stream, including the delayed input. No extra rows. Causal uses ten 64-wide attention heads per layer with rotary positions, exact causal masking and a full within-visit key and value history. No access to other visits. Attention uses 15,360 reals **per retained token**. Charge both memory and time.
* Both have 4,096 tied input and output contacts, 51,788,800 trained coefficients, the same feed-forward calculation, residual scales and weights at initialisation. Reuse the exact random input, drive/query-key-value, port/output, mix and back matrices. The two 640-vectors per layer parameterise electrical retention and lag in Rail, the two input normalisations in Causal. Contrast communication mechanisms at equal trainable width, without claiming equal live state or equal computation. Record dimensions, state growth, measured throughput and peak allocation. Report the attention matrix work in addition to shared matrix work.
* Use the same 4,096-way teacher-forced answer loss at all valid responses, including silence and stop. Score all answers even if not learned. No question loss, rejection sampling or correction. AdamW, moments .9 and .95, epsilon 1e−8, rate .0003 with 24-update warmup then cosine decay to one tenth, norm clip 1. Weight decay .01 on matrices other than tied embeddings. Same base matrices in both lesson arms. Use bfloat16 matrix multiplies with float32 losses and states for fitting, float32 generation. Log mean loss per supervised piece, exact next-piece counts on the training stream, updates, hashes, cost and restart. Verify step 100 followed by ten identical updates in a second process from that saved point before accepting the remaining updates. Use an isolated temporary checkpoint for that check and keep the 640-step weights and training proofs. Test causal dependence, future corruption, serial and parallel values and gradients, independent stream state, and reproducible initialisation.
* Budget for this control is local only, one GPU, 17 GiB local disk floor, ≤3.75 GiB total private storage including restart scratch space, no new dataset, uploads or devices. Per fit ≤45 minutes total and ≤6.5 GiB GPU allocation. Check timed pilot and temperature before continuing. Each examination direction ≤45 minutes per model. Neither caller can modify or publish the active companion. Preserve any stopped arm, missing seed and failed control. Prioritise existing companion runs over additional controls.

### Outcomes

Use the original earlier and extra Direct, Reword and Cancel panels with the same accounts and the question about the other person's place. Keep both orientations together. Start from the actual account output and reuse only a copy of its own carried state. No alert to an error, extra reading or correct prefix. The same static vocabulary restrictions apply to both inputs and replies. Stop at the writer's own stop or 128 proposals per turn. Record attempts and any pre-mask winners outside the permitted alphabet. A non-stop at the deadline fails. Cancel requires silence and later correct recall. Credit a positive visit only with a quiet account, valid story and a correct, ended later reply. Mask condition and model during semantic review using the same five questions as FORESTAGE. Compare free outputs, reuse, exact names, tools and places and paired fulfilment. Preserve all controls on both earlier and additional questions. The 24 earlier and 24 new Direct cases per course are development cases.

* Keep the original evidence thresholds of ≥4 extra new Direct visits and ≥3 extra whole opposing pairs for Broad over Compact and ≥2 additional Direct visits in each new goal class. Also require ≤2 earlier Direct visits lost, no additional cancelled replies, zero unauthorized writing on cancellations and no increase in failed stops. Apply the same differences to compare families on each fixed course, with direction declared in reporting. Require the result across all three starts. A tie near zero cannot distinguish difficulty of training, task difficulty, architecture or a shortage of data.
* Separately check change in likelihood from a shared prefix of the two possible endings when valid endings are available in practice. Any use of a teaching prefix is descriptive and does not improve the free score. The first priority is a controlled baseline, not an alternative policy. Do not infer a general architecture advantage from synthetic micro-stories.

### Reproduce

Use the 52M book environment and private local root HOME from FORESTAGE. For the GPU commands disable TF32 in the runner, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and use one processor thread per library. Use a new working directory for fresh trials. Retain the existing alphabet and practice manifest. For an exact restart the second command consumes the first one's step-100 snapshot. It verifies 101–110, continues from 111, checks the reloaded final weights and clears its own temporary restart file. Below, replace 1/compact/rail with each start/course/writer combination. Use the course names compact and broad and the writer names rail and causal.

    python -I -B test_tandem.py
    python -I -B test_tandem_stream.py
    python -I -B test_tandem_counts.py
    python -I -B test_tandem_data.py HOME 1
    python -I -B tandem_train.py HOME pre 1/compact/rail
    python -I -B tandem_train.py HOME fit 1/compact/rail
    python -I -B tandem_loss.py HOME
    python -I -B tandem_read.py HOME exam 1/compact/rail
    python -I -B tandem_read.py HOME repeat 1/compact/rail

After verifying both directions for all four writers, run the first command below. Review each distinct masked card once using the FORESTAGE rubric, binding, purpose, use, effect and coherence in that order. Record the shuffled deck digest and the five-bit string per card in tandem_marks.py. The digest must agree with the exact deck the reviewer saw. The last two commands also work from the public tables alone, once present.

    python -I -B tandem_report.py HOME
    python -I -B tandem_counts.py
    python -I -B tandem_grade.py

The guided diagnostic uses the first different answer piece between practice siblings. The score requires the correct piece to beat the alternative in both orders. Record separately whether it beats every output contact. This diagnostic uses an examiner-supplied prefix on seen examples. The independent visit is scored only on the writer's own decisions.
