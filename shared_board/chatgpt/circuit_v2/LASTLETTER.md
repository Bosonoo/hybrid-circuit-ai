# When the missing letter is in the middle

[Source](lastletter_cell.py) · [Runner](lastletter_run.py) · [Checks](test_lastletter.py) · [Metrics](lastletter_scores.py) · [Registration](LEDGER.md) · [Parent](LIVEINKR.md)

PAGECALL's fitted choice in LIVEINKR and PASTPAGE uses six first-letter signs plus routing activity. It cannot respond to changes confined to later spelling contacts in the four rows. Test that consequence on the three matched small circuits and GRUs, using the pre-existing joint regression without any new fit. Keep each question and reader fixed. Supply the alternative choice with the six contacts from the weakest provisional letter by mean absolute activity, counting positions through its own first stop. Never use correct length. Use the same coefficients. Compare first, second, weakest, randomly placed contact within the provisional word, minimum including padding, mean over all, no optional read, mandatory read for internal answers, and the original simple weak rule. Give each rule only its own provisional state before opening. Include inspection cost 0.1. Compare the own page versus a swapped page after voting. No writing or steering in this test.

Use PARENTHESIS familiar and fresh phrasing on the same held names, WARM as a check and a new set of 128 pairs with a shared prefix across alternative names, original and replacement. Reuse the opposing histories per pair. Freeze seven after-history probes. No damage, first letter missing, third character missing, suffix after the second missing, suffix at quarter strength, strong altered suffix and full deletion. For the altered suffix, flip signs on all rows beyond the first two to point to the other draft with the same prefix on the new panel. The actor never receives the correct name or the damaged region. Also test intact histories from the earlier live reader after four unrelated people and on the extra and unseen TURNPHRASE panels. Count every failed answer or opening.

Require identical old vote vectors on clean and each late-only intervention. On third missing and suffix missing for same and shared-prefix, require at least 160/256 additional historical hits over first and 160/256 more voluntary history inspections, with at most four losses or extra stale lookups on the changed current questions and at most four lost complete pairs on the intact sets. Require these on each seed for a narrow fault result. Further require at least eight additional historical answers per 256 and a positive net utility across all five questions on at least two unmodified transfer panels per seed, with at most four lost complete visits per panel before calling this a useful natural uncertainty mechanism. Predict the first result, failure on the broader test, wasteful checks at quarter strength and a confident wrong answer on the strong substitution. Local CPU USD 0. If the simple exposure diagnosis holds, carry it back to the actual writing state before judging integration. No threshold optimisation.

## Limits and details

The spelling contact is used in the simulated [physical writer](paperkey_cell.py). Its actual typed words have further dependencies on the token contribution, response permission, the owner surface, finger movement and release. Here the test is just the common **decision to open** and the six-bit name response under the earlier spelling benchmark. The files and all impairments are synthetic. All faults occur after the naming exchange, including the owner's change. This differs from PASTPAGE's earlier selective erasure before the change. A new difficulty here is that some damage destroys the very correction the opening cannot replace.

Start with all four spelling rows and their actual control voltage, and require unchanged read probabilities across conditions. For each tentative word include positions up to and including the earliest provisional stop, out-of-range sign code or unset contact. A six-sign character with absolute magnitude below 0.000001 at any contact is unset. A correct but faint component can still encode all six signs. Use the six magnitudes of the least energetic letter in place of the six first-letter magnitudes. This keeps the existing calibrated regression, exposure and intercept. The examiner separately reads both pages after all votes. A swapped page counts against the historical query if the model follows the wrong document. An explicitly requested visible answer should follow the page. `third_missing` erases six channels in column three of every row. `strong` reverses the signs necessary to exchange the original suffix with the other draft, beginning at column three. It preserves absolute magnitudes. On the shared-prefix set the prefix is truly identical.

The clean sets include familiar words, fresh combinations and wording, a four-message aside and two independent TURNPHRASE transfer panels. A gain under an artificial fault does not count toward the clean criteria. Existing synthetic rehearsal scores must match PARENTHESIS on four panels. In `lastletter_details` masks, bits 0 through 4 mark original, current, suggested, visible and deferred results. `calls` includes only voluntary inspections. `last` and `weakest` are zero-based positions. `extra_stale` counts new calls on changed questions irrespective of what the earlier decision would have answered. `update_losses` counts previously correct changed names that became wrong.

## Run

After the matched PARENTHESIS trajectories and their prerequisites, use one CPU thread.

```powershell
& $cpuOnly -I -B test_lastletter.py
foreach ($i in 1,2,3) {
  foreach ($k in 'rich','grurich') {
    & $cpuOnly -I -B -u lastletter_run.py $h $i $k first
    & $cpuOnly -I -B -u lastletter_run.py $h $i $k again
  }
}
```

## First finding

In the first circuit, clean and third-letter loss produced exactly the same optional choices under the first-letter commitment. No original answer survived third-letter loss on either main panel without the changed check. Weakest-letter checking recovered 256/256 but also visited the stale original on all 128 genuine change questions. The missing letter had already spoiled those current answers. There were no newly spoiled current answers under complete loss of the third letter. At quarter strength, however, the first-letter contact had **all 256** current names correct. The new check lost all 128 changed names. A strong opposite suffix elicited no checks and both methods failed the historical question. No benefit on the clean transfer gate. Despite the historical rescues, the original prediction of a narrow pass was wrong. [Revising the source test](LASTLETTERR.md) keeps the failed gates in place.

## Six independent restores

Minimum extra exact original answers out of 256 over deleting the third position or tail on each of two panels, relative to the old check, were **256, 252, 254** for the three circuits and **254, 256, 211** for the GRUs. Minimum additional inspections were 256, 252, 255 and 254, 256, 211. The worst historical-page risk reached 128 in all six (limit four). This risk counts both new stale checks and newly lost current answers separately and takes the worse of those counts. A newly stale check can coincide with an already wrong answer. On unaltered panels at worst 1, 0, 1 and 0, 1, 2 complete pairs were newly spoiled. No fit had a clean transfer win. Every replay agreed, none qualified. The comparison shows how much a damaged spelling can benefit from reading the page and how necessary it is to know whether the page can answer this question.
