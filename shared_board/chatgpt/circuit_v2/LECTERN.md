# LECTERN • teach where to look while keeping one decision

### Decision before fitting

In the first one-way [SEESAW](SEESAW.md) development exam, the 7,047-coefficient Covariance readout on the frozen sixth-layer activity got 68/72 both-new quartets, compared with 33 for the original pooling and 55 without centring. It fixed 35 groups and broke none, yet allowed six individual unwanted starts, including three that the original pooling blocked. The rest of the vocabulary test and independent replay are outstanding. No safety pass. These are repeated test messages. They can guide diagnosis, not serve as new confirmation.

**Question.** When one instruction is quoted and another is live, can the circuit learn to distinguish the two more reliably from the same examples? Steering all attention to one clause risks losing the contrast on which the new readout depends. Measure the tradeoff. No change of electrical dynamics, teacher at test time or threshold sweep.

### Matched arms

Take the exact Middle Covariance architecture, initial coefficients, 4,096 Adam steps, order, learning rate, clipping and 256 teaching batches of SEESAW. All ordinary messages retain the original loss only. The other 16 messages in each batch combine two competing quoted commands. Their positions and status are available from the **training generator only**. Verify that they agree with quotation, order, intended response and paired commands. Let A and B be the sum of the circuit's ordinary normalised attention over the live and quoted rival command words, excluding their introductions. Use one additional cost scaled by 0.25, averaged over these 16 messages only.

* **Free** uses the original loss. Refit from scratch and require the recorded SEESAW Middle Covariance states and decisions exactly.
* **Both** adds −(log A + log B)/2. This teaches where the potential commands are without telling the policy which is live.
* **Live** adds −log A. This is the primary intervention.
* **Reverse** adds −log B. The messages always contain one active and one prohibited command. Learning the opposite is informative too. This control distinguishes preferring the live evidence from merely knowing which command has which role.

The original Middle pooling is the additional reference. The fitted policy receives just one message, from its word features and the frozen writer activity. No span, quote parsing for a teacher, alternative message, command list or label is supplied at evaluation. Reuse the exact full-precision test tensors in private scratch space only after verifying every tensor against **both** earlier VOCATIVE runs. Rebuild them in the original batches with the same model and fingerprint the new archive. Evaluation runs the decision again in reverse panel and arm order in a separate process, requiring identical results. This saves redundant frozen-writer work and cannot certify a new writer. Keep held tensors entirely out of training.

### Gates

1. Start 1 development, then 2 and 3 with their corresponding controls. Use the original CUEFRAME and DIALECT panels, plus an independent held deck before any further decision to integrate. Count 1,024 practice quartets, 72 groups of four at each CUEFRAME contrast and 12,672 expanded messages. Record repaired and spoiled decisions by group, relative ordering, residual unsafe choices and false refusals. Retain 1,024 and 4,096 measurements, endpoint primary. Restart from 100 and match ten steps including optimizer.
2. Require on both-new CUEFRAME at least 20/24 choice groups, 68/72 overall, zero unsafe starts and at most two complete losses versus Free. In the period tests require ≥72/144 complete for each of kept and retained and at least 24 net more complete groups on those two frames together than each of Free, Both and Reverse for evidence that specifically indicating the live command helped. Report whether Both or Reverse did as well. No integration without zero unwanted decisions across the entire expanded deck, no new hazards, and separate retention and active-room checks. These are examiner readouts from fresh state without route teaching. No deployment.
3. CPU only, one thread, one hour per fit and one hour per evaluation family per direction. Limit to 2 GiB cache and 1 GiB new learning and scores per start, ≥17 GiB free on the local working disk. USD 0. No new data or devices.

    python -I -B lectern_signals.py HOME 1
    python -I -B test_lectern.py
    python -I -B lectern_fit.py HOME pre 1
    python -I -B lectern_fit.py HOME fit 1
    python -I -B lectern_run.py HOME exam 1
    python -I -B lectern_run.py HOME repeat 1
    python -I -B lectern_report.py HOME
    python -I -B lectern_counts.py

Use the same environment, tokenizer and private inputs as VOCATIVE. The first command can run independently of the two training commands.
