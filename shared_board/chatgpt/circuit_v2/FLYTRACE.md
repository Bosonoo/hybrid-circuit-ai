# FLYTRACE • wrong memory, wrong move or both?

Frozen 2026-12-24 07:50:55 UTC before extracting these error types. Use the published [FLYPULSE](FLYPULSE.md) answers and later [FLYFOLD](FLYFOLD.md) controls. No new fit, fee, physical experiment, prompts or downloads. This is a retrospective analysis. The earlier aggregate scores are known. Fresh FLYFOLD cohorts will be reported separately. Do not reclassify earlier gates.

The notebook moves among six people. In one order it changes hands between A and B, then B and C. In the other, the order reverses. The ending also contains an imagined exchange at the same position. The same first 21 or 45 events precede both endings. If the machine consistently thinks the book was with the wrong person before those endings, it might still apply both sequences correctly to that belief.

1. Given one set of events, asking about the six possible initial holders must yield six different final holders. If two answers coincide at least one must be wrong. Count correct permutations, wrong permutations that are still one-to-one, assignments with collisions, and those with any tied output (priority). This measures the chosen answer. It cannot tell us whether finer evidence survives in the voltages. Treat ties as failures.
2. Independently undo just the three closing events on each answer. Classify each of six pairs of answers as both right, a single shared **wrong** implied holder, incompatible implied holders, or a tie. Split a shared wrong holder according to whether the answers differ between orders. A same-answer case could simply ignore both endings. In the stronger case the two orders produce different responses consistent with one incorrect entering belief. This is an algebraic compatibility check only. No examiner-provided holder, inverse, rule or score goes to the model.
3. Use seeds 1–3 and all available aligned, shuffled, broad, cut, minimal and GRU controls. Publish counts per seed including the short no-prefix condition. The data repeat people, order twins and scenarios. Do not treat them as independent samples. Earlier and new 24-event groups have distinct endings and the 48-event group includes the new 24-event history as a suffix. Keep denominators separate. Rebuild using only public outcomes.
4. Expect collisions to outnumber wrong one-to-one maps on the original local layout at 24 steps. Expect nontrivial shared wrong starting beliefs in at least a tenth of erroneous opening pairs. A majority of failed pairs consistent with a single wrong belief on all three seeds would justify testing interventions before the last exchanges. If incorrect pairs instead imply inconsistent holders, inspect the changing operation and interaction with a distractor. Count each effect separately. No promotion or anatomical claim from these measures.

## First 15 observations • 24 December UTC

Use `python -I -B test_flytrace_public.py --build` after rebuilding the upstream public tables. Verify with `python -I -B test_flytrace_public.py --public`. This has no model or tensor-library dependency. It verifies duplicate arms across the two sources instead of counting them twice.

| Original 24 events, geometric | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Correct choices of 768 | 653 | 706 | 582 |
| Correct full six-way maps of 128 | 52 | 80 | 32 |
| Wrong one-to-one maps | 0 | 0 | 0 |
| Maps with repeated holders | 76 | 48 | 96 |
| Tied maps | 0 | 0 | 0 |
| Complete two-order groups of 64 | 19 | 35 | 12 |
| Both answers correct for one opening, of 384 | 313 | 345 | 272 |
| Shared wrong implied entry with changed answer | 30 | 15 | 46 |
| Shared wrong implied entry with unchanged answer | 8 | 3 | 17 |
| One answer right | 27 | 16 | 38 |
| Both wrong with incompatible implied entries | 6 | 5 | 11 |

All 220 failed six-way maps contained repeated holders. This completely accounts for failed maps on these cases. It gives no evidence that the internal states became identical. All three seeds cleared the one-tenth screen for changed answers consistent with a common wrong belief. The broader majority prediction would hold only on seeds 1 and 3. Seed 2 gave 18/39. Shared wrong implied entries also happen when the positive return is cut. As an example, there are 65 changed and 39 unchanged pairs on that first seed. The algebra alone cannot attribute this result to the geometry, identify exactly when a mistake happened, or say that a particular earlier fact was erased. Next use the actual states.
