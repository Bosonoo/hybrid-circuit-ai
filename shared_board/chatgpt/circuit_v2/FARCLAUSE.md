# FARCLAUSE • which words can change a write?

## Question

In LOOM, BROADLOOM and DAMASK a write from one word compares that site's voltage with potential destinations up to six words away. Each of those sites is itself driven by a five-word neighbourhood. The direct write distribution out of one word can therefore depend on local word features within eight positions. Changing only words farther away, with the local positions, punctuation and length held fixed, should leave that distribution unchanged, for every set of weights. A statement like "Imagine that ... the key is now with Sam" could therefore make the same deposit at "key" as one starting "I confirm that ...". This is a statement about the specific source row of the pair probabilities. Other deposits, their superposition, the writer, the output route and answer can all still differ. A row in the word pair matrix is distinct from a row in the persistent association matrix.

## Decision and controls fixed in advance

First check structural reach with three fresh initialisations and the 52M OPEN lexical front end on CPU. Then reuse all three BROADLOOM prior and paired DAMASK add and residual starts as they finish. Never select a checkpoint on this test. No fitting, paid work, device use or new data. Limit to 60 minutes per process, one CPU thread. This is an intervened diagnostic. Neither a learned policy result nor a comparison between architectures. The control for a remote marker is the same marker put next to the change, with exactly the same sentence lengths. A second control removes both markers by using identical lines. Report the direct word-to-word pairing voltage, total mass written from the source, and the change in stored evidence at that address. Use the numerical site positions only for scoring.

Each seed draws 96 paired histories, alternating destination and item transfers. Use synthetic people, equipment and places from the LOOM practice vocabulary with fresh permutations and an unused destination. Only the first two people are mentioned. Compare two similarly worded contexts differing in whether to keep or merely consider the change. Move a fixed surrounding passage to put its distinguishing words near the affected source, or at least nine positions away. Keep words, lengths, case and punctuation at both affected sites identical across the two histories within each distance. Reuse the same opening bank and a blank sham. The story setup and query wording are deliberately simple.

Supply the fact query address and number of reads to find out whether any useful change reached memory. Grade entire destination spelling including stop, and preserve the other item. These interventions exclude automatic question understanding and the conversation writer. Check a natural opening deposit and an examiner-provided correct opening as separate rows. For the latter, use a further control that makes only the one exact residual update on real moves. Include a frozen deposit control. No branch is shown the other branch's response.

I predict zero changes above 1e-7 in any direct write probability and the total write mass from a distant source. Near cues should produce at least one detectable difference per fresh start. I predict fewer than 48/96 paired destination successes under distant wording for each existing trained mixer, even on the supplied opening. A difference of 20 pairs between near and distant forms, or fewer than 48 distant successes with at least 88/96 exact-control pairs, on at least two residual fits would motivate testing a learned line-wide permission term. The control must still preserve the second item. Any distant cue effect on the direct pairing calls for checking the support argument. Changes to the net stored evidence can arise even if the local bound holds. Recheck the three current model fits before any change to the recipe.

## Fresh controls

The exact support check passed on all three initialisations. Each used a fresh mixer and a verified OPEN embedding. Every nearby rewrite changed the intended pair weight by more than 1e-7 (96, 96, 96). At distance none changed any element of that word's write distribution (0, 0, 0). The direct row was identical. At the same time the projection of the complete updated matrix at that address differed on all 96 cases in every start. Other words can still change what comes back, through overlaps and clipping. Similarity of the final answer alone would miss this distinction.

The untrained mixer completed no pairs even with a supplied opening. With the opening and corrected update both supplied, the diagnostic recovered 96/96 per start. With no update it recovered zero paired outcomes. The predictions on fresh initialisations were right. This does not establish the trained failure rate. Hold the method decision for the trained copies.

[Individual paired responses](metrics/farclause_fresh_items_001.csv) · [summary](metrics/farclause_fresh_summary_001.csv) · [decisions](metrics/farclause_fresh_decision_001.csv) · [digests](metrics/farclause_fresh_runs_001.csv). Changes labelled ppb are scaled by 1e9 and rounded to integers for storage. Sensitivity is measured before rounding. Each of the 96 histories recurs with both placement choices and two opening conditions.

Use the pinned CPU environment with the original tokenizer. Pass the private source directory as INPUTS. No trained copy is read in the first command beyond the fixed base lexical contacts. When the training arms are complete, run the second line for original, add and residual individually.

    python -I -B farclause.py INPUTS fresh
    python -I -B farclause.py INPUTS ARM TRIALS
    python -I -B farclause_counts.py fresh

## Trained checks

Completed each original run on all three starts. Every cell below counts entire paired visits out of 96 with the opening supplied. A success requires the original on the imagined branch, the corrected answer on the true one and preservation of the other object on both. The correct source for each question and the depth are supplied. No story or conversation is credited here.

| Trained update | Nearby pairs | Distant pairs | Exact intervention at distance |
| --- | --- | --- | --- |
| BROADLOOM prior | 0 / 0 / 0 | 0 / 0 / 0 | 96 / 96 / 96 |
| DAMASK add | 2 / 0 / 0 | 0 / 0 / 0 | 96 / 96 / 96 |
| DAMASK residual | 25 / 20 / 27 | 1 / 0 / 0 | 96 / 96 / 96 |

All twelve models, including the three fresh controls, changed the direct write distribution in 96/96 nearby pairs and zero distant pairs. The three residual fits changed the *combined* evidence projected at the source in all 96 distant pairs. Each also preserved the other answer on all 96. With learned initial writes, the residual route completed 25 / 22 / 27 close and 0 / 0 / 0 distant pairs. The early predictions on the scope and the low distant score held. No result establishes that the rest of the model failed to see the cue. All three residual starts meet the stated condition to test line-wide permission, with losses of 24, 20 and 27 pairs at distance. RAVEL also met its condition. The held full-writer checks still apply before HEMSTITCHR fitting.

Verify without training or weights.

    python -I -B farclause_counts.py fresh original add residual
