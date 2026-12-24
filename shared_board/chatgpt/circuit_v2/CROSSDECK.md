# CROSSDECK • how much overlap comes from the lessons themselves?

Audit 2026-12-24 14:21:45 UTC, after a preliminary tally from the separate review. Use only the earlier three locked FORESHADOW teacher decks and the first 16 submitted stories per seed from the SHIPYARD pair condition. Require the original individual and aggregate hashes, the exact story generator and the saved normalised practice evidence. Split on the existing grading boundaries. Count one to five consecutive sentences without crossing stories. Include repeats. Compare the teacher on deck i with the next cyclic teaching deck. Compare the learner's output with the learner's own deck and with that same next deck. Check whole-story matches separately. Track all-three coverage, exclusive matches and frequencies of common sentences. Repeated cases and conditions are dependent. No claim about copying from unexamined material. Keep the synthetic texts out of Git. Count the number of distinct items separately. Expect teacher single-sentence overlap above 75% on each seed and a small gap between own and neighbouring matches, consistent with the owner's side review. No fits, downloads or charges.

## Verified comparison

First run looked up receipts before reading the inputs. The corrected hash check then found a discrepancy in the denominator. Of 48 histories there were **45 submitted stories**, 16 / 16 / 13. The three missing submissions all belong to seed three. They are failures with zero sentences. The 44 distinct normalised outputs include the single empty string, leaving 43 distinct submitted stories. All 48 records remain in the recount. No whole submitted story matched that seed's FORESHADOW lessons.

| Sentences in a row | Lesson vs next | Writer vs own | Writer vs next |
|---|---:|---:|---:|
| 1 | 76,817/91,489 | 322/385 | 323/385 |
| 2 | 43,000/80,737 | 177/340 | 179/340 |
| 3 | 17,559/69,985 | 79/295 | 76/295 |
| 4 | 1,871/59,233 | 12/250 | 8/250 |
| 5 | 187/48,481 | 1/205 | 0/205 |

Seed order, teacher single-sentence matches to the next lesson set were 25,551/30,456, 25,599/30,489 and 25,667/30,544. The three sets shared 288 of the writer's 385 sentence occurrences. Only seven occurred solely on the corresponding writer's lessons. Of the 322 own matches (117 distinct), 249 had at least 100 occurrences in that practice set. Median frequency among matches 332, including misses 309. The prediction held. Repetitive teaching explains why overlap is a weak copying test here. The statistic cannot establish originality. Regenerate with `python -I -B crossdeck_scores.py --write` on the private archive. It verifies individual answer hashes, original run and replay, code and regenerated practice sets. Seed zero means pooled, never another fit.
