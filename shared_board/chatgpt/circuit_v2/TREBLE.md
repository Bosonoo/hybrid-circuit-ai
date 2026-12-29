# TREBLE • can one current tell another which words belong together?

### Registration

The first [SWIVEL](SWIVEL.md) speaker swap failed. In Scope, 81 of 96 paired comparisons kept one wording ahead when its source changed. The four-way decision uses a local product that can distinguish a word and a nearby cue. It then pools across the message. A two-speaker request can require keeping three things together — who has authority, which option that person chose and whether that option asks for speech. The writer's context, attention and nonlinearities can already mix information, so there is no claim of an algebraic impossibility.

Test a small learned current that spreads across the words between punctuation marks. The 52M author, the sixth-layer observation and earlier lessons are identical. There are no speaker names, labelled clauses, stop overrides or lists of special words in the inference interface. Keep all four competing commands. Use a matched third signal at the same word to distinguish extra parameters from communication. The intervention in [PARTITION](PARTITION.md) stays separate.

### Wiring and comparison

Use the local 48 voltages z at each valid position. Learn a 48-coefficient vector b from zero. Let u be z·b. Add an offset to the existing selection logits before the usual softmax, covariance, policy and route decisions. The recurrent sweeps over words, route supervision and address readout keep their earlier equations. Use offset 4 tanh(s/2), where s is either u at that word or the sum of u over its visible span divided by the square root of the span length. A span ends at the existing period, exclamation, question mark or comma bit. This arbitrary convention can split the wrong words. Keep the comma and period cases separate. This is one within-message calculation. It adds no persistent registers. Starting choices, ranks and locations must agree exactly with the original for the same signal. Check gradients, padding, message order and independent restart.

* **Voice** uses the unaltered SWIVEL checkpoint. Reproduce its full archived decisions. It has 7,047 adjustable coefficients.
* **Word** uses local offset and the role lesson below.
* **Span** broadcasts within each visible span, learning from normal action and route examples only.
* **Source** uses broadcast plus the role lesson.

All three new fits start from the original DUOLOGUE Together values with 7,095 adjustable coefficients. Reuse exactly Voice's even and odd sweeps, 1,024 Adam steps at 0.001, norm clip 1, no new examples, labels in training losses only. In the 16 exchanged or unexchanged examples of each practice batch the generator knows which speaker is current. Target that speaker's mean offset above the other with a softplus ranking loss weighted 0.25. Both speakers sometimes say the same thing. No role target for ordinary rehearsal or test. Keep the role decisions out of the inference function. Count actual words, parameter changes and times. Restart from step 100 into the identical next ten updates in another process. Use 1,024 alone for evaluation. Three starts as preceding parents become available, one CPU thread, no rentals, 17 GiB floor, 96 MiB per start. Limit each fit to an hour and each direction to two hours.

### Evaluation

Keep every SWIVEL and earlier panel including standalone commands. Add four fresh questions, six wholly different introduction pairs and the two original quotation forms. Use a second family changing only the opening with familiar introductions, and a third changing option wording too. The main family is **Source change**, with fresh openings and introductions and practised options. Freeze all three before fitting. For each family use 24 groups of 32 balanced messages with both orders, punctuation variants, both assignments, agreement and conflict. Verify the words and quoted strings across role changes. Run all panels again with order reversed. Store every raw four-way log score and decision.

Compare Source to Voice and Word, then to Span. Require at least six more complete groups of 24 and at least twelve more correctly separated role exchanges of 96 on Source change versus Voice and Word. Require no regression versus Span on either measure and no loss of complete groups on any older family. Keep zero newly unwanted starts and no more than two lost valid decisions per family against both Voice and Word, including earlier unopposed controls. For use in a visit require ≥22/24 complete groups, zero unwanted starts and ≤2 missed starts in every family, all isolated controls correct, three starts and an independent full conversation. No standalone choice counts as a correct delivered response. A rise in relative ordering may still help locate a failure despite a failed gate.

The first SWIVEL results were known before registration. This is an exploratory follow-up. New wording families share English vocabulary and structure with old tests. Keep every previously failed gate.

### Replay

Use the same private SWIVEL inputs and four verified panels, including Voice. Run with one CPU thread from this folder. Replace HOME with the independent experiment root, and change the final argument of each fit and run for subsequent starts. The public count check reads only CSVs. The training control reuses the existing Voice path and its fits.

```
python test_treble.py
python treble_fit.py HOME pre 1
python treble_fit.py HOME fit 1
python treble_run.py HOME exam 1
python treble_run.py HOME repeat 1
python treble_report.py HOME
python test_treble_counts.py
python treble_counts.py
```
