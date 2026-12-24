# RELAYTIME • Should this circuit keep thinking?

Registered 2026-12-23 21:29:07 UTC. Before a larger build put BRIDGEWORK's second step on probation in V2.5. It is a learned relay inside an engineered memory. An occupation can be two links away from what works. Deeper untrained paths may confuse related people. There is no assumption that repeatedly changing a strong belief improves it.

## Decision before fitting

* Use exactly the earlier BRIDGEWORK parent, language channel, learned spelling gate and recent KNOTWORK bank for each of seeds 1, 2, 3. Assess the 52M writer, small circuit and original small GRU separately. Local CPU, USD 0 additional. No GPU order for this study, no owner data or devices. Keep the 17 GiB floor. The GRU is the previous parameter-comparable small reference on the same original training, with no homologous word graph. There is no 52M GRU. A disconnected controller gets no new advantage from the repeated reads. This tests a change within each circuit, without a between-family efficiency claim.
* Freeze the exact earlier 960 cases and previous order plus a new 576-question location test. The old cases are repeated development data. For each of 24 withheld job and device groups, independently reverse who has which device, which device is on the hill or in town, and which place's device works. Ask separately for the person, the device and its signal. This adds a relationship and new language. Hold all 192 worlds out of practice and keep all 24 answers for a group together. Also run 48 incomplete accounts and 48 paired complete accounts for a clarification audit. The incomplete version has two possible working devices and gives no clue which works. Ask for the job. Count a query only if the circuit generates a question mark and a relevant term. Report stray guesses, silence, stops and paired valid answers separately. A question mark alone cannot establish useful clarification. No new labels or intervention on test.
* Compare free greedy output at every depth from **1 through 8** from the same post-message state. The first propagation is the old drive. Each later propagation repeats the old second relay on the last currents. Keep the first half of the readout unchanged. Depths one and two must reproduce the previous outputs, including six-piece opening checks and older tasks. No output, repeated observation, memory write, prior answer feedback or additional clock tick during a pass. Only the small reasoning field evolves. The writer then receives the resulting spelling current and advances using its own actual words. This probes an untrained extension beyond two. Do not call it a measure of the largest useful depth of a retrained system.
* Train only a shared stop probability on the 2,160 earlier word exercises. At each step it may see the current query mixture, output concentration, changes to the field and current step. Use expected correct-word negative log likelihood clipped at 16 plus .025 per pass, eighth stop forced. It never sees the target, future evidence or question class at evaluation. Use the first stop probability of at least .5. Compare a learned controller with the question mixture disconnected, equal-cost reassignment of the chosen depths by a seeded cyclic shift within each panel and the best fixed schedule. For the three-question tests mix question kinds within panel. Frozen cases are not a source of thresholds. Check a true early exit against the full trajectory. No deposited links change, including on a branch that stops. Charge 131 sentence contacts, 131 recencies, a 131 × 131 association field, 8 relay paths, known tokenisation and spelling connections, controls and the writer. All expert wiring from [BRIDGEWORK](BRIDGEWORK.md) remains. This measures conditional computation from supplied text only.
* On **each seed** require at least 90 of 96 common jobs, 75 of 96 new-wording jobs, at most two fewer other core answers on either panel than fixed two, at most one fewer old answer, no new speech on quiet cases and at most two fewer preserved openings than the disconnected writer. To claim useful timing also require a joint common and reworded score within two answers of the best fixed depth on those 576, at least twelve above shifted, and at most 1.75 passes on average on those same questions. An alternative quality result requires at least twelve more right than both the best fixed and shifted with mean no more than four. No credit for speed without measuring it. Require 80% on every kind of location question and 12 of 24 complete groups to claim the extra link. To claim clarification require 40/48 paired requests correct and at most one unwarranted question on their complete controls. Compare repairs with newly introduced errors, depth use, unstable switches and fixed points. Re-evaluate from restored weights in reverse batch order. Direct answer improvements have to survive a separate integrated test.
* Predict depth two will beat one on jobs, less so on signal, with no reliable third-pass gain and no pass on location, clarification or joint adaptive criteria. A lower update magnitude may still accompany a confident error. If propagation beyond two fails, the next controlled test should teach distinct depth requirements at matched exposure before revisiting scale.

The experiment does not silently advance time on the simulated desktop. An eventual companion must still be able to cancel an action while it thinks, remember an outstanding question and voluntarily consult a document. These remain independent requirements.

## Fixed implementation before fit

Held set SHA-256 60324dbd7cf25f9f4b86bd7de6f9a68bebb27fba1eefc7155e1d6b91cc508633. All 1,632 prompts distinct. No overlap with the three relevant spelling practice forms or switch training. The original 2,160 questions contain 2,160 / 2,156 / 2,157 distinct wordings per seed. The new cases and old ones all fit within eight clauses. Stop gate is 24 inputs → 12 tanh → one sigmoid, 313 coefficients. Inputs are the learned 16-way mixture plus peak, gap, normalised entropy, change in probabilities, average and maximum change in the relay, stability of the winning word and elapsed fraction. Question-blind removes the 16 mixture channels only. Both small and large readers share a given seed's gate. Twelve epochs of 36 full batches of 60, Adam .008, clip 1, random seed 496061 plus fit index, permutation seed 496361 plus index. Stop at the first probability ≥.5. Compare original GRU on the same cases. Cyclic control shifts timed depths using a nonzero offset chosen by an independent generator from seed 496961 plus fit index, in panel order. Select by fixed-depth replay only after checking the actual conditional stop and the resulting drives. The issued pieces then feed back to the author. Record the CPU timings per block. The no-evidence wording does not request a clarification. A relevant question must contain a question mark and at least one device, work, device condition or site term. The full counterpart requires the exact right job including its stop.

## First start and commands

The first seed's two stop fits used 2,961 and 4,325 passes over 2,160 practice prompts. Restoration agreed throughout practice. The first small author check used the lightweight CPU build and stopped at the inherited PORTAGE configuration assertion before evaluating an answer. That training receipt includes the framework build. Keeping the same code, the original 2.14.1+cu130 installation on CPU restored the writer and matched 64/64 reference outputs in the quick check. Two installations are used below. There is no override of the version or file checks. Use the CPU installation for the stop fit with the dependency path as in [commands](COMMANDS.md), and the original matching installation for the writer on CPU.

```sh
for i in 1 2 3
do
  for p in check fit restore
  do
    "$CPU" -I -B relaytime_fit.py "$H" "$i" "$p" || exit 1
  done
  for a in onceballadlarge barebriefbase bareequalres
  do
    for p in check exam replay
    do
      CUDA_VISIBLE_DEVICES=-1 "$PY" -I -B relaytime_run.py "$H" "$a" "$i" "$p" || exit 1
    done
  done
done
"$PY" -I -B relaytime_scores.py
"$PY" -I -B test_relaytime_public.py --public
```

Use `CIRCUIT_V2_HOME` and `H` for the same private data directory. No private reader state or text in the tables. A check of zero complete writers is only a test of file handling.

## First frozen writer, development only • 23 December

The original seed-one 52M circuit completed the exam. The first two replies per prompt matched 1,920 historical outputs over 960 questions and opening tests. Replay, other seeds, and the small comparisons were outstanding at this reading. No selection, change to training or gate. The following are short responses using the supplied word memory.

| Policy | Familiar jobs /96 | Rephrased jobs /96 | All three kinds on both /576 | Propagations on these 576 | New location jobs /192 | Old openings preserved /192 |
|---|---:|---:|---:|---:|---:|---:|
| One | 0 | 4 | 338 | 576 | 25 | 190 |
| Two | 96 | 87 | 516 | 1,152 | 66 | 179 |
| Three | 11 | 13 | 361 | 1,728 | 93 | 192 |
| Four | 8 | 16 | 359 | 2,304 | 40 | 192 |
| Five | 13 | 13 | 362 | 2,880 | 39 | 192 |
| Six | 14 | 15 | 365 | 3,456 | 38 | 192 |
| Seven | 12 | 14 | 362 | 4,032 | 43 | 192 |
| Eight | 15 | 15 | 365 | 4,608 | 44 | 192 |
| Learned stop | 96 | 87 | 517 | 768 | 66 | 179 |
| No mixture | 96 | 87 | 516 | 1,162 | 66 | 179 |
| Reassigned timing | 0 | 4 | 340 | 768 | 66 | 179 |

The circuit learned a strikingly simple allocation. All occupations received two passes and every tool and effect received one on both main forms and on the location problems. This alone accounts for the main timing result. It saved 384 propagations versus two, repairing five answers and spoiling four. Three instead of two repaired six and spoiled 161. The device and effect scores on location under its own timing, 78 and 33, were weak too. None of 48 missing-evidence cases prompted a relevant question. Twelve used all eight passes. Only nine of 48 clear controls were correct. The older responses were unchanged at 23/96. The stop met the numerical pass saving on the two main forms alone but missed the opening requirement. Pass count does not measure wall time or the entire author cost. Allocating work by type leaves an open question about responding to difficulty within a type.

## First replay complete, all three author comparisons

The result above matched the saved large responses and traces in a separate process. On the smaller circuit, one / two / three / timed scored 329 / 511 / 355 / 514 of 576 with the same number of calls as the larger circuit in each comparison. The small GRU gave 290 on the same questions, without access to these intermediate steps. The timing switch satisfies the narrow timing mark for the small circuit on seed one. No arm satisfies the quality requirements. The two sizes also differ in architecture and prior lessons. No 52M GRU for comparison. These are direct short answers with a supplied inventory. [PAGEWIRE](PAGEWIRE.md) measures actual delivery on its own device.

## All nine held comparisons • snapshot 102

Across 576 questions per fit, two fixed propagations → timed. Small circuit 511 → 514, 516 → 536, 528 → 531. Large 516 → 517, 450 → 477, 536 → 538. The timed calls were 768 / 962 / 768 against 1,152. Matched small GRU 290 / 281 / 346 with its own recurrence. Only seed two met the quality mark on each circuit size. The large fit also missed the timing mark on seeds one and two. The switch can save calls with little change in accuracy. It does not reliably earn a quality upgrade. Extra calls can undo a correct answer. No claims about a 52M GRU or an autonomous general reasoning policy.
