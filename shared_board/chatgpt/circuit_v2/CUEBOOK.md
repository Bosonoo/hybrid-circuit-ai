# Does the writer bring the right word into the story at the right time?

The author has two different jobs. It must choose who could help and what could work. It must also let that choice shape the sentence it is writing. [BRIDGEWORK](BRIDGEWORK.md) tested answering short questions. CUEBOOK tests the word inside the story.

## What changes

Each [STAGECRAFT](STAGECRAFT.md) or aligned 52M writer receives a small extra set of electrical contacts. One copy produces each reply. The language state runs throughout the answer, with the same earlier banks, feedback from the issued pieces and a new short-lived spelling current. The [word contacts](cuebook_memory.py) read the same owner input as the writer in clause and recency form. Three soft mixtures can draw different words out of the same incident. The short whole-answer read is separate. The mixes use 48 coefficients in addition to the 21,353 recent word-reader parameters. Names in a story still have to come from the writer. There is no lookup of expected answers.

A [linear switch](cuebook_gate.py) has 558 inputs and 2,795 coefficients. Its inputs are word presence, recency, the assistant boundary and the square roots of this writer's current piece probabilities at the relevant spelling contacts. At each output step it divides current between five options. It can stay idle, give a short response, or bring the occupation, item or signal into a sentence. The last three routes allow the preceding space and do not supply an end marker. The current has gain 20. Only spelling paths consistent with the issued piece can continue. All pieces compete with the underlying writer at the next step.

The extra inductive biases matter. The 131-word spelling table is fixed from practice, including words outside the answer inventory. The [encoder](cuebook_data.py) splits clauses at punctuation. The reader has synthetic practice labels on the words to find. Switch training adds a label for the position and type of the first piece of the desired word. These assignments are privileged during training. The test supplies no question category, timing, correct piece, desired verb, desired outcome or story prefix. This switch supervises *nouns* and the signal word. It has no mechanism that guarantees the rest of a sentence will agree.

## Test

Rebuild the same contacts on 2,160 examples and fit the three mixtures on practice only. Freeze those values. Extract causal training features on the first replies of 72 × 16 new practice histories. Fit for eight passes, batches of 256 positions with final partial batch, Adam .05 without weight decay, norm clip 1 and 8× positive-event weight. The matched negative control shuffles timing labels. The small GRU is a GRU writer with the very same auxiliary circuit contacts. There is no size-matched 52M GRU.

| Condition | What reaches the writer |
|---|---|
| off | Original writer |
| learned | Current from the learned switch |
| scrambled | Same exposure with timing labels permuted |
| exchange | Learned timing with read values from the twin where the other device works |

The exchange is an examiner intervention. It changes the read values of the initial turn, leaving the writer's text, question and other sensory contacts intact. Rate both the actual story and its match to the wrong world. The two wording families, 24 groups × four versions, short questions, interruption, reset and old prompts are shared with STAGECRAFT. Cases in the same group are related. The combined screen requires a properly formed story, the right occupation and device without their rivals and the matching late signal. The original stricter mark also needs the associated material. See [DRAMATURGY](DRAMATURGY.md) for checking actions and reading the masked examples, and [the ledger](LEDGER.md) for all cutoffs frozen before fitting.

## Reproduction

For each completed small baseline use a fresh output directory and the private originals, one process per command. Set `$i` in 1, 2, 3 and `$a` to `barebriefbase` or `bareequalres`.

```powershell
& $py -I -B -u cuebook_run.py $h $a $i check
& $py -I -B -u cuebook_run.py $h $a $i train
& $py -I -B -u cuebook_run.py $h $a $i exam
& $py -I -B -u cuebook_run.py $h $a $i replay
```

The large version reuses only the previously verified public and synthetic SEAFOLD parent. It repeats the 360 aligned updates so no later weights or states leave the local archive. `cuebook_pack.py` assembles a 378,880-byte separate appendix of fixed code and numerical practice and test inputs. Verify both signed-off digests and the allowed file sets first. No screens, credentials, personal material, live memory, or optimiser state in the outbound study. Only use a new isolated scratch directory with the matching original course packet and appendix extracted. No provider access is needed to read the results. The transport and the experiment are separate.

```powershell
& $py -I -B -u cuebook_pack.py $h 1 2 3
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -I -B -u cuebook_large.py . cuda verify
python -I -B -u seafold_trial.py . cuda aligned pre course
python -I -B -u seafold_trial.py . cuda aligned fit course
python -I -B -u cuebook_large.py . cuda train
python -I -B -u cuebook_large.py . cuda exam
python -I -B -u cuebook_large.py . cuda replay
```

[Transport interface](cuebook_ferry.py) · [Fixed output envelope](cuebook_wire.py) · [Validation and recovery](cuebook_receive.py) · [Billing extraction](cuebook_receipts.py) · [Results and independent checks](cuebook_scores.py)

The transport enforces a fixed return schema, byte limits, hashes, reproducible restart records, numerical ranges and normal versus reversed outputs. Only a verified result enters the reserved local slot. The controller uses a unique worker, absolute watchdog, no simultaneous orders for this study, and teardown on both success and failure. Private provider records and weight files stay out of the repository. For the masked examples lock the ratings before inspecting scores.

```powershell
& $py -I -B cuebook_scores.py
& $py -I -B cuebook_receipts.py
& $py -I -B test_cuebook_public.py --public
```

The last command is the public arithmetic check. The original aligned comparison and its repeat share training data and starting author. A repeated fit is not an independent seed.

## First completed 52M author

The first paid attempt stopped after the parent transfer because the caller passed the two expected digests in reverse order. Neither a weak check nor any fitting followed. The caller now passes these by name. All three accepted and rejected local order checks behaved as expected. The next worker completed the course, restart at update 60 with ten matching updates, learned and shuffled practice, normal panels and reverse replay. [Cost](COSTS.md) includes the failed attempt.

| Wording | Condition | Short answers /288 | Role /96 | Working item /96 | Late signal /96 | All three with structure /96 |
|---|---|---|---|---|---|---|
| Common | Off | 118 | 38 | 28 | 6 | 1 |
| Common | Learned | 286 | 89 | 65 | 62 | 41 |
| Reworded | Off | 102 | 29 | 23 | 6 | 0 |
| Reworded | Learned | 231 | 48 | 32 | 9 | 3 |

On the common joint measure the shuffled switch got 5 and opposite evidence 0. Both scored 0 on reworded trials. The first panel cleared this study's gate. The reworded panel failed. Adding the required job material left only five common stories and zero reworded successes. The [masked quality test](DRAMATURGY.md) and [read timing](VERBCLOCK.md) show why these improvements alone fall short. These are sibling branches within 24 worlds, with an earlier aligned writer for comparison, not free owner dialogue.

[Answers](metrics/cuebook_panels_01.csv) · [Criteria](metrics/cuebook_decision_01.csv) · [Per-case changes](metrics/cuebook_changes_01.csv).

## Second 52M author

All four conditions verified in reverse order. In the common condition the author used the role, item and signal together with structure in 2/96 without reading and 42/96 with it. Both shuffled and opposite readings got zero. Exact short responses rose from 126 to 269 of 288. With rewording the story count rose from 0 to 8 and the short responses from 70 to 232. The common panel passed the narrow test and the reworded one failed. Only 3 common stories covered the expected material, one with no rival. None covered it on the reworded test. The small writer's first forward-only report has no passing panel. Reverse confirmation was still pending at this initial reading.

## Third author and three-seed result

All three large fits rebuilt their corresponding original author weights and replayed every exam. The third common joint count rose from 2 to 32. Shuffled got 3, exchange zero. On reworded instructions it rose from 1 to 2, with shuffled 1 and exchange zero. The large writer cleared the CUEBOOK common criterion on 3/3 seeds, reworded on 0/3. The broader claim fails.

| Seed | Short questions, common /288 | Reworded /288 | Common joint, off → on /96 | Reworded joint, off → on /96 | Common plus material /96 | All four common worlds /24 |
|---|---|---|---|---|---|---|
| 1 | 286 | 231 | 1 → 41 | 0 → 3 | 5 | 3 |
| 2 | 269 | 232 | 2 → 42 | 0 → 8 | 3 | 3 |
| 3 | 274 | 211 | 2 → 32 | 1 → 2 | 2 | 0 |

Across the repeated development situations that is 829/864 and 674/864 exact short answers. The much harder question is how the chosen device is used. The [action tests](DRAMATURGY.md) and [timing](VERBCLOCK.md) fail to justify a claim of stronger storytelling. Some valid prose can miss a practice-pattern test. These runs do not establish free-form reasoning, long plots, an unassisted reader or safe desktop use. A change to earlier access is under way.
