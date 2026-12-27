# BATONR • does a withdrawal cancel the entire story?

## Decision and holdouts before fitting

[BATON](BATON.md) found a bias for approval at the end and major difficulty with local rejection. A clause that retracts an option and a clause that retracts the entire request can share the same words. The new study isolates the **combination of approval and rejection clauses seen together**. Keep the same 52M surfaces, 24,754-weight electrical attention and 24,250-weight GRU, states and measurement. The complete current line is given to this part of the circuit as in BATON. No supplied parse, list of topics or classification of a cue. Soft weights over the words and no-topic contact. Only the initial practice teacher knows spans. Spelling, memory, safety and action controllers stay untouched. The retained author is a source of its existing word contacts. This study can reject a writer extension. It cannot qualify the author for deployment.

* Three starts, 1,024 updates of 32 examples at Adam .001, global clip 1. Restore step 100 and require exact steps 101–110 and a fresh-process reverse-order check as in BATON. Use three pairs of independent clauses and one short construction per update with different topic pairs. In **Locked**, a given clause always has the same partner when both appear, apart from order and content. In **Mix**, allow recombination across positions. Both orders and both topics each time. Preserve both approval and rejection counts, training messages per topic length, unigram multiset, padding budget per update, single-topic practice, the exact null examples and number of steps. Prohibit held combinations from the practice pairs including the null trials. Include quotations and partial vs full withdrawals, later approval, unrelated chatter and earlier short constructions. Earlier BATON courses serve as a reference only. Different number of updates and vocabulary. Only compare Locked vs Mix directly.
* Preserve BATON's 600 cases, **all** absolute gates and earlier diagnostic floor. Its new questions are now development cases. Require the joint winner and majority criterion. Add 48 groups outside that set with a never-seen pairing of two familiar clauses, and another 48 groups with new language. Each group of four requires the same two topics in both positions and both competing intents. Additional true cancellations and quotation-only requests on new questions must choose no topic. All these groups hold out both new tasks and invented words. Hold out complete sentences. Report first and last approval, quote, unrelated and cancellation failures, and how many new groups have all four correct for every start and comparison. No caller supplies goal labels after fitting.
* Require ≥36/48 new combinations and ≥24/48 new wording groups, ≥46/48 new whole cancellations and ≥42/48 new quotations per start, in addition to BATON's full requirements. To attribute an advantage specifically to recombination require ≥4 extra combined new groups (both sets summed) on every start with no loss exceeding two opposing pairs on the older challenge and no loss of more than two cancellations. Compare crossed and uncrossed GRU too. Permit a separate diagnostic in a free author only if a single electrical course meets BATON's original diagnostic floor and ≥28 new combinations, ≥12 new wording, ≥40 new cancellations, ≥36 new quotations on each start. Prefer the simpler Locked course on a tie. Keep old permission gates unchanged. No inference rule or fallback based on this test. Pre-register any follow-up.
* CPU, one thread, one hour per start per phase, 17 GiB free, bounded 1 GiB private records, no rental or new data source. Check input invariance, deterministic replay and gradient flow, retained teacher-free measurements for every group. An improvement confined to recombined familiar clauses would show a mechanism to pursue. It would leave open what happens when people phrase requests naturally.

### Training deck freeze

The initial generator used different sentence prefaces across a trio of clause combinations, so a capital letter could move even when the words matched. The case-sensitive check rejected it before any fit. Use the same preface per trio, with a new choice per update. Deck `d5f3ac25a81250a96f225c42d58e30c02a62bad5159d6ddb86a11f13f8d64f4a`, 1,080 trials, 1,071 distinct messages. With the full mixture both positive clauses and negative clauses occur in each position. Each practice update has three long problem pairs with four versions each, one shorter pair with four versions, four single approvals, eight withdrawals and four other no-topic messages. **Locked** binds partners in the longer forms only. Both arms see the same simple cancellation frames. The longer approvals and rejections at distance 16 in the practice lists never occur together in practice. No new wording group or test topic is used as a paired lesson. All held strings, raw word counts and supervised spans checked before fitting. CASES is directed text from synthetic owner requests. No outside dataset.

Per start and arm, 463,819 / 463,733 / 462,784 non-padding words, padded to 787,200 / 789,536 / 785,600, 32,768 messages. Identical seeds for corresponding conditions of the original attention study. Always restore the new checkpoint and keep the last update, including on failure.

```
python -I -B batonr_cases.py
python -I -B batonr_fit.py HOME check 1 2 3
python -I -B batonr_fit.py HOME pre 1 2 3
python -I -B batonr_fit.py HOME fit 1 2 3
python -I -B batonr_measure.py HOME exam 1 2 3
python -I -B batonr_measure.py HOME repeat 1 2 3
python -I -B batonr_measure.py HOME grade
python -I -B batonr_counts.py
```

As for BATON, HOME contains the three existing spelling surfaces and final recount is repository-only.

## Results • no entry to the free author

12 fits of 1,024 updates and 12,960 evaluations. Step 100 resumed exactly for all fits, and all exams replayed. Values are complete groups of four out of 48 except for the last two columns, each a count of correct nulls out of 48. Starts 1, 2 and 3 respectively. Columns use the original retained challenge (Four), the new held pairings of familiar clauses (Combine), fully new phrases (Unheard), and new withdrawals and quotations.

| Processor, course | Four | Combine | Unheard | Called off | Quotation |
|---|---|---|---|---|---|
| Electrical, Locked |9,12,17|35,35,36|14,14,15|47,48,48|20,32,6|
| Electrical, Mix |7,11,16|39,40,40|18,14,17|47,48,48|17,27,7|
| GRU, Locked |5,5,8|26,31,26|8,11,7|48,48,48|31,31,24|
| GRU, Mix |7,8,13|31,42,38|14,15,11|48,48,48|21,29,4|

The electrical Mix score rose by 8, 5 and 6 on the two new four-way panels combined. On held pairings of familiar clauses the approval-first versus approval-last counts were 88/90, 91/91 and 88/94 of 96 each. With new wording these were 52/60, 40/60 and 51/65. Earlier opposite prompts were 19/4/14 → 18/5/10 of 24. Earlier cancellation after a candidate topic in BATON's Cancel set went 45/48/48 → 39/48/48. All electrical fits passed the old 24 withdrawals, all 48 old quotations and all 48 unrelated chats. The 7/48 new quotations on the third Mix start are a warning against relying on one wording. The proposed change missed its retention test. No start clears the full gate and neither learner is authorised to trigger writing from these selections.

These results address identifying words only. [Decision counts](metrics/batonr_decision_001.csv) · [position and group breakdown](metrics/batonr_summary_001.csv) · [gains and losses](metrics/batonr_change_001.csv). The next check is whether the current word representation can distinguish two instructions with identical words when only quotation marks move.
