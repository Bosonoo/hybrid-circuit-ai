# SHUTTLE

## Does a story request still bring the right facts to mind?

The first COMMONROOM desktop-free console fixture answered three questions and withheld two answers as requested. It did not begin the story. I inspected that fixture before designing this diagnostic. It contributes to the results and is not independent. No fitted parameters change. No audio, other input channel, external lookup, or paid work.

Use starts 1–3 and both directions of the saved repeated exams. Require exact checksums for every new address, spelling proposal and matrix on the main six-turn path before interpreting anything. Test the BROADLOOM prior model on 96 six-turn histories and the identical checkpoint on 48 COMMONROOM visits per start. Keep all counterfactuals together, score each start, and report the actual emitted reply separately. A changed memory cannot be blamed on generated text without a real return path. In this specific design only owner lines update these 64 × 256 links.

For the first question about the holder, the two-step place question and the other follow-up, compare normal output, the isolated normal spelling current, exact requested depth using the learned query, and that same depth using an examiner-supplied source address. Compare the latter two against the matrix immediately after the initial account. On a request for a story, measure simultaneous exact spelling of person on read one and place on read two using the story request address. Also test the earlier self-selected address from the place question against the current matrix. This last intervention is a trace transplant for diagnosis only. Use the entire 4,096-symbol alphabet including the first stop, with no constrained candidates. Count the direction of all changes and all four reversals together. Track proposals to wait, tell and recall separately. Never count a forced address, stop, depth or class as an answer.

I predict exact facts under the supplied address on at least 40 of 48 story starts per seed. I expect a weaker story query than a factual one. A loss of at least 10/48 repaired by the earlier location query on two or more starts would justify testing whether the circuit can learn to recover that focus itself. If at least 40 story requests already have both correct latent answers on each start, prioritise conveying them to the writer. If the initial matrix is at least 10 cases better than the current one on two or more starts, test later writes first. These are directional tests for the next experiment, never a release gate. Preserve the original scorecard regardless. Bound the whole audit to an hour per seed on CPU with the trial volume above 17 GiB free. No training or hardware change.

## Reproduction

Complete both BROADLOOM prior and COMMONROOM exams and repeat them in new processes. Use the same INPUTS and private TRIALS root in the pinned CPU environment. Set CIRCUIT_V2_HOME to TRIALS. No free-form model replies are exported.

    python -I -B shuttle.py INPUTS TRIALS
    python -I -B shuttle_counts.py

The table named summary counts exact emissions in spoken. For stories this field is the complete structural and mention check. Depth and normal are identical for the story row, since a story needs both raw reads. For simple questions, normal uses the learned blend of the two reads and depth selects the requested one. Address means examiner-assigned starting word and requested depth. Old uses the matrix after the initial account. Earlier reuses the place question's own address. Cosine is the mean match between the query and the requested key times 10,000. The four-way groups require all counterfactuals. No interventions feed back into the writer in this audit.

## First start

Of the 48 real writing turns, 28 were empty. The control sent only 4 towards ordinary writing, 28 towards waiting and 16 towards retrieval. The original story request made both facts available to a full spelling read in just 3 cases. Reusing the model's earlier question address reached 8, improving by five. Supplying the exact requested object as an address brought the score to 13. On the same 48 histories before the questions, the earlier question's address or the supplied one gave 48, and even the exact later request gave 32. The request address has not been recomputed during these substitutions. I was wrong to expect at least 40 after the questions.

The separate serial visits were different. Of 96 first holder questions only 32 came out right. The pure spelling route gave 52 and the exact source and depth 57. Even with both supplied to the initial matrix the harder implied place reached only 29/96. Improving focus or preventing later writes alone cannot explain those lost facts. [Breakdown](metrics/shuttle_summary_001.csv) · [decision counts](metrics/shuttle_findings_001.csv).

The mixer in this version updates from owner lines. The original body also consumes generated words, but its later state does not write into this matrix. The interference measured here occurred in two incoming questions. It does not show that speaking those answers caused the loss. [DAMASK](DAMASK.md) directly tests a selective update and an identical course with the original rule.

### Three starts • 1,440 examined retrievals

With both source and depth supplied for examination, the original matrix gave 48 / 48 / 48 of 48 correct targets. The later matrix gave 13 / 16 / 12. With depth supplied alone, exchanging an earlier focus changed 3 / 0 / 10 to 8 / 16 / 11. Repairs were 6 / 16 / 9 and spoils 1 / 0 / 8. The [registered diagnosis](metrics/shuttle_findings_001.csv) supports a loss in the matrix. The criterion for a focus-dependent gain failed on two starts. Story deliveries were zero. Under the separate serial tests, even an examiner-supplied address and depth on the older matrix produced only 29 / 35 / 47 implied places out of 96. These probes modify signals and cannot earn visit credit.
