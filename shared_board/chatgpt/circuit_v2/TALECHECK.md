# TALECHECK • which parts of an event did the writer combine?

This is a retrospective check of [TINKER](TINKER.md), registered after seeing three mechanical hits from the first Fixed fit. It never modifies those grades. The model was told the desired outcome word in the story request. It received no previous test answer. The initial question, tool and worker checks are asked in separate copies.

Run the public test with `python -I -B talecheck.py test`. Run `python -I -B talecheck.py check` for 2,592 positive and negative fixtures. With the original verified private outputs, run `python -I -B talecheck.py INPUTS TRIALS` after the TINKER public test. Use the same private homes, tokenizer and isolated interpreter. The [items](metrics/talecheck_items_001.csv) link every score to the original story through a fingerprint. [Use and consequence tests](metrics/talecheck_scores_001.csv), [reuse](metrics/talecheck_transfer_001.csv) and [practice controls](metrics/talecheck_practice_001.csv) have separate denominators.

## What counts

Keep the first explicit named actor, one of the six practice use verbs, and a known tool with its definite article. Check the actual actor, tool and expected physical wording, then the coincidence of the effect and at least one term identifying the intended situation in the next two sentences. Reject a conflicting use or a second situation satisfying that test. Require the original form test. A second character mentioned outside those patterns can escape detection. A valid paraphrase can also be missed. A human check of a Fixed success suggested competing credit for the solution, even though the second name was outside this rule. Keep that hit.

For overlap lowercase to alphabetic words and split at end punctuation. Within each of 2,048 regenerated practice stories, keep every sentence, adjacent pair and the exact two-sentence target event. Remove the name at the start of the action, retaining the action from the verb through the end, plus the next sentence as written. Score each component and the pair. Do not cross stories. Count occurrences, not unique lines. Compare against an equal-sized deck from seed i mod 3 + 1. Both courses use the same templates. Sentence matches alone cannot distinguish copying from ordinary use of the shared generator.

## First seed • 48 opposed assignments over 12 situations

| Criterion | Fixed | Varied |
|---|---:|---:|
| Both separate short replies right | 16 | 35 |
| First recognisable use has both right in the story | 19 | 23 |
| Correct in short replies and use | 10 | 19 |
| No recognised use | 2 | 8 |
| Requested effect with the intended subject nearby | 11 | 19 |
| Original grounded successes | 3 | 9 |
| Pass the extra event and form checks | 3 | 9 |
| All four versions right, out of 12 | 0 | 0 |
| Hold actor fixed, change working tool, both events right out of 24 | 0 | 3 |
| Hold tool fixed, change actor, both events right out of 24 | 0 | 0 |

The nine Varied successes fell across four families as 2, 3, 0 and 4. The Fixed successes all came from the last family. Every Varied hit had previously seen its action and its following sentence separately. None had seen that combination even with the name removed. The neighbouring deck gave the same result. Fixed had three familiar actions, two familiar following sentences and zero familiar pairs among the three hits.

Varied matched 1,372/1,521 sentences in its own deck and the same number in the neighbouring deck. It matched 1,179/1,473 adjacent pairs at home and 1,180 away. The two generated practice decks shared 63,521/64,544 sentence occurrences. Fixed matched 1,444/1,602 sentences in either deck. This supports narrow recombination under a tight grammar. It leaves independent plotting, prose quality, spontaneous planning and transfer to a new physical domain unproven. Further seeds are pending.

## Second writer

For the 48 changed requests the independent check [matched the intended action](metrics/talecheck_scores_001.csv) on 4/4 Fixed and 7/7 Varied event credits. Neither passed a whole set or a complete visit. On the familiar 24 it matched 7/7 and 6/7. Retain the mismatch. This is an additional lexical check over the writer's actual answers and 2,592 synthetic controls. It cannot certify that the rest of a scene makes sense.
