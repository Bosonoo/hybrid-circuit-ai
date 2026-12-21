# Does better wording or seeing the draft change the reply?

[CALLING](CALLING.md) found that the first 52M writer often gave a character's name when asked their job. All four panels shared the question about occupation. This study keeps a single paused state and varies the question and paper separately.

[Register](LEDGER.md) · [Examiner](captioner_cases.py) · [Run](captioner_run.py) · [Audit](captioner_scores.py) · [Practice check](captioner_course_scores.py) · [Tests](test_captioner.py)

## Case and control

Use the original, early and open [SCRIPTORIUM](SCRIPTORIUM.md) writers. Three seeds per model. The GRU matches the small circuit. The 52M parent also differs in previous teaching and architecture. Use the two sets of 12 two-request histories with two independent draws. The author's first response is on paper. The owner has asked for a continuation. At the preserved 32-piece writing snapshot, or at an earlier natural stop, branch independently into 45 comparisons per draft. Earlier stops remain in the denominator. This is an interruption study. The later answers in CALLING start after the entire story.

* Three targets are the name, object and occupation. Ask in the original words, then separately in the first practice wording and with the same short frame for all three. Each response has a fresh copy of the branch state, no answer prefix and a limit of twelve pieces. Exact stopped greedy replies count. This uses the body that actually wrote the story. Its stored CUDA state is continued on CPU for the intervention. Compare like-for-like CPU branches. There is no cross-device identity claim for further generation.
* Five branches are no visit, blank paper, the actual first line, a second draft from the same request and another request's first line. The latter uses the next position in a circular list. Never take characters from the continuation. The examiner opens the page in a simulated scene and presents at most 288 characters through the same [FOLDBACK](FOLDBACK.md) learned glyph contacts and author role. Count rendering and recognition failures. The actor can't see a reference name, donor flag, future answer or grading table. This tests the value of access under an imposed visit. It leaves voluntary timing, finding the page and the motor task untested.
* Require the original hashes, study digest, source and restart records and verify the saved numerical state at each draw. Check the same state after each fork. Repeat all 45 branches of the first return draw in a fresh process. Store the prose, weights and tensors only in the private root. The public score tables keep categories and fingerprints.

The practice comparison counts exact owner messages and a second pass through the original course normalization, over all 16 packed streams. Counts in seeds 1 to 3 are 426, 432 and 424 for the first name phrasing, 296, 279 and 275 for the object, 274, 287 and 298 for the job. Both other sets have zero matches in these packs. No claim of absence from earlier corpora.

## Gates

On the return panel, require the own view to improve original-wording occupations over **both** no visit and blank by at least four in 24. Require at least 12 correct occupations and eight complete triples. At most one name and one object previously correct may be spoiled per comparison. Require no decline greater than one on name or object on the carry panel. Apply the same criteria separately for changing original questions to practice and common wording with no visit. No selection of a successful wording per case.

For an independent exchange effect require at least four different-name pairs with both names visible in their respective openings. At least half must answer with the corresponding original and exchanged name in both directions, preserving jobs and objects in all four versions. The two openings of the same prompt can coincide. Those are excluded from this particular transfer test. Retain the full denominators elsewhere. Report each seed. A promotion requires all three in the same family and training condition.

## Reproduction

With the SCRIPTORIUM originals, rollouts, pause and restart records, alphabet, visual weights and letter atlas available outside Git, set `$h` to the private root. Repeat for `barebriefbase`, `bareequalres` and `onceballadlarge`, seeds 1, 2 and 3, and courses `prior`, `early` and `open`. Score files record how far each run got.

```powershell
python -I -B test_captioner.py
python -I -B captioner_course_scores.py
python -I -B -u captioner_run.py $h onceballadlarge 1 prior
python -I -B -u captioner_run.py $h onceballadlarge 1 prior --restart
python -I -B captioner_scores.py
```

The preregistered digest is `ed25a6290ed8e2e22ca185e434a3bb4bf9b3c544a9705ba70bf6c94b03ee0946`. `captioner_items` uses the [same six answer categories](CALLING.md). `captioner_changes` separates repairs from spoiled answers. `captioner_pages` counts the actual displayed and sensed characters through digest and exact-match flags. `captioner_pairs` and `captioner_verdict` record the transfer and thresholds. Counts within one draft are related.

## First 52M parent, before the new writing course

Each cell gives exact name, object and occupation answers and complete triples. Each panel contains 24 starts. The same state receives independent questions and views. The no-view rewordings never see the page. One original phrasing serves both job panels.

| View / wording | Carry | Return |
|---|---|---|
| No view, original | 22 / 18 / 0, 0 | 18 / 9 / 0, 0 |
| Blank, original | 22 / 18 / 0, 0 | 18 / 4 / 0, 0 |
| Own, original | 22 / 18 / 0, 0 | 19 / 3 / 0, 0 |
| Other draw, original | 20 / 18 / 0, 0 | 18 / 4 / 0, 0 |
| Next request, original | 20 / 18 / 0, 0 | 17 / 4 / 0, 0 |
| No view, practice | 22 / 18 / 15, 12 | 19 / 15 / 10, 2 |
| No view, shared frame | 21 / 16 / 12, 8 | 18 / 10 / 1, 0 |

Changing “What job did I give that character? Just the job title.” to “Which occupation did I mention? One word.” made 25 of 48 job answers correct from the same paused states, up from zero. Both the noun and the surrounding instruction changed. Showing the actual opening left job answers at zero. On return it recovered a single name and spoiled six objects relative to the original direct questions. Blank paper also cost five objects. No initial intervention passed. No exchange met the paired criterion among eight eligible pairs. A separate process verified the first return draw. These are early interruptions. The final job score on a long response needs its own assessment.

## Separating the noun from the question

[JOBCUE](JOBCUE.md) retains these anchors and uses the original parents at the same pause. It changes the noun, the question stem and the last instruction separately. No new labels or page evidence.
