# FOURFOLD • show the same instruction with both possible distractions

## Frozen during CONTRALTO cache preparation

[QUADRANT](QUADRANT.md) found 413/960 correct four-way groups in the first fresh FRESNEL comparison for Covariance. Reversing the rival explained just one group. Changing which command was live moved the score in the correct direction twice for 802 groups, including many cases where the wrong decision prevailed. A training message in [CONTRALTO](CONTRALTO.md) varies the relationship between the intended and rival decisions across openings. Within a particular opening and assignment of phrases, the two are still either always opposed or always aligned. Can the same circuit learn to depend on the appropriate words by varying one quote at a time in practice?

### Fixed course

Keep the same layer-six stream from the frozen 52M circuit, Covariance and original 7,047 coefficients, current observation only. No hand-selected words at inference. No change to the text, memory, route or motor policy. Same 4,096 Adam steps, 32 messages per step, learning rate .004, global clip 1, exact restart at 100 through 110, 1,024 and 4,096 saved. Report the final step. Three starts as the corresponding parents become available. Maintain exact word counts over each four passes, including every unrelated request. Preserve the original labels, individual phrases, punctuation, choice of active commands, ordering and examples in both directions. More unique combinations within the same token budget are the change of interest. Track piece lengths and padding.

* **Crossed** reuses the verified CONTRALTO checkpoint. The same context sees only its original two command combinations. Each arm has identical initial weights. Assert exposure in the training samples and update records.
* **Rotate** adds the two missing combinations by exchanging the inactive quoted command between each pair of matched training messages, preserving everything else. Alternate original and complementary examples every two passes. Every group sees both orders, both decisions and both distractions. This is the primary change in lesson content.
* **Together** uses exactly the Rotate corpus at exactly the same frequency over four passes. Group the four examples for a context in one update, alternating which half of the contexts are presented. All 16 ordinary requests remain in their original positions. The independent check compares whole message-label multisets at each complete four-pass boundary.
* **Equal** adds 0.05 times mean smooth L1 of half the difference of the ordinary-versus-quiet log leads for two messages with identical active quote and different distraction. Compute over the eight matching pairs in each Together batch. **Shift** rotates the complementary messages by one group within each active sign for the same number of comparisons. This separates teaching which changes to ignore from merely reducing decision variation. Compare with BARLINE's earlier midpoint test. None of these training comparisons enters evaluation.

### Decisions

1. Keep the original 72 both-new CUEFRAME quartets, FRESNEL 120 fresh and 24 reference groups and the CONTRALTO 120 groups as development readings. Require identical source signatures against the original exposures, decisions and public totals. In a new confirmation deck, use ten new introductions, four new openings, familiar words, recombinations and unseen commands. Score each independent message, every four-way pattern, and each entire 32-message group, including paired orders and punctuation. Repeat in another process reversing tests. No fitting on requests or replies from these panels. A held phrase can contain practised words. Do not infer performance on unconstrained English.
2. To support more combinations require Rotate ≥8 net additional new complete groups vs Crossed and ≥2 more on unseen commands. To support joint teaching use those same criteria for Together vs Rotate. Equal needs those gains over **both** Together and Shift. In each comparison require no new wrong quiet decision, no more than two spoiled original CUEFRAME quartets and no net loss on either prior broad deck. Preserve every failed comparison. Report which arms consistently follow the active voice vs the rival, false refusals, repairs and spoils, changing decisions when just the rival changes, and actual cost.
3. To consider an arm for further practice require ≥108/120 new groups, ≥36/40 new commands, ≥9/12 per introduction, ≥95% valid releases under either punctuation, zero wrong quiet decisions across all four decks, ≥66/72 old quartets and ≥20 per old family. Still require the earlier full gates, actual earlier exchanges, free writing and safe device outcomes before integration. This study cannot enable an input device.

Single CPU thread per job, ≤1 hour per preparation block, fit and panel per direction, ≤1 GiB additional private files per start, 17 GiB local space floor. USD 0. Use the VOCATIVE CPU and tokenizer setup. All private outputs go to the local working root.

    python -I -B fourfold_cases.py
    python -I -B test_fourfold.py
    python -I -B fourfold_material.py HOME cache 1
    python -I -B fourfold_fit.py HOME pre 1
    python -I -B fourfold_fit.py HOME fit 1
    python -I -B fourfold_run.py HOME exam 1
    python -I -B fourfold_run.py HOME repeat 1
    python -I -B fourfold_report.py HOME
    python -I -B fourfold_counts.py
