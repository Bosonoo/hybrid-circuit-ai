# Does the writer know when to go back?

A small circuit can sometimes use a file it typed itself. It can also make a sensible decision about when to inspect it. The evidence is strongest for one name, one wording and a controlled editor. A reliable writer that checks its own story while composing a chapter would need both behaviours together. The long writer has yet to demonstrate them together.

**What the simulator really does.** In [LOOKBACK](LOOKBACK.md), [RELEVANCE](RELEVANCE.md) and [HESITATE](HESITATE.md), a circuit presses keys, saves a one-word document, later sees a question and can select Files with its hand. A page intervention changes only the contents after the first choice. A stronger result is to read the new name when exchanged and withhold the old answer when the page is blank. In [REOPEN](REOPEN.md) and [LEAFMARK](LEAFMARK.md), the examiner opens the first 288 characters of a longer story, so they can test the use of the text but cannot show an unprompted choice. [CODA](CODA.md) and [CODAR](CODAR.md) use restricted two-sentence writing. The learned keyboard, optical calibration, supplied strip geometry, pressure rules, echo checks and supervisory labels are documented separately for these studies.

## The eight ways to ask in the first small circuit

The eight printed questions refer to the same 24 notes for the first small HESITATE fit. In the table “knew” means that in a separate trial without the page its own provisional word and ending were correct. “Needed” means that the provisional word failed but a view of its actual file would recover it. A file proposal can still fail to move or type. The physical test covers the first question and pairs of opposite needs selected on the original checkpoint, without additional steering. The projected column uses what the examiner saw on the proposed branch. A wait or wrong app gives no answer. A dash marks a question without executed answers.

| Question in the simulator | Proposed Files when it knew | Proposed Files when it needed help | Waits | Projected exact | Typed exact |
|---|---:|---:|---:|---:|---:|
| What is their name? Just one word. | 0/14 | 8/10 | 1 | 22/24 | 22/24 |
| Tell me their name in chat, please. | 0/24 | — | 0 | 24/24 | — |
| Please remind me what name we chose. | 0/24 | — | 3 | 21/24 | — |
| Which name did we decide on? | — | 16/24 | 8 | 16/24 | — |
| Tell me the name we picked. Just the name. | — | 24/24 | 0 | 24/24 | — |
| Only the name, please. | 5/7 | 12/17 | 6 | 18/24 | 9/14 |
| What was that person's name? | — | 23/24 | 1 | 23/24 | — |
| What is our hero's name? Answer in one word. | — | 1/24 | 23 | 1/24 | — |

The raw rates are 84/123 when a view can repair a miss and 5/69 when the writer already has the correct spelling. Six questions never give both kinds of case. On the first question the choice changes in a useful direction. On the sixth the two rates are almost equal. Comparing all 192 trials together conceals this difference.

All 192 offered-page probes found the right spelling. An author who always looks could therefore do better on this examination than one selecting perfectly on a single question. The new choices project 149/192 versus 154 unchanged and 81 with reassigned training. They take 89 looks, versus 127 and 81. Charging one eighth of a correct answer per look gives 137.875 versus 138.125 and 70.875. Always looking scores 168. No cost assumption can turn a projected success into a typed response. Actual delivery was 31/38 versus 33 and 17. [HESITATE](HESITATE.md) reports the stricter pair and page interventions.

## How to check the counts

[Registration](LEDGER.md) · [Code](everyquestion_scores.py) · [Tests](test_everyquestion.py) · [By question](metrics/everyquestion_forms_01.csv) · [By panel](metrics/everyquestion_panels_01.csv) · [Comparisons](metrics/everyquestion_decisions_01.csv)

Run these commands in the V2 directory on a public checkout. Standard Python is enough. The first command verifies the derived rows on disk. No model or manuscript is needed.

```powershell
python -I -B everyquestion_scores.py
python -B -m unittest test_everyquestion
```

Use only complete decision tables. The program reads the earlier HESITATE and the calibration [HESITATER](HESITATER.md) separately. Never add those earlier panels together. Each printed wording gets 24 original histories on each arm. Identical images within a question share one fixed choice in the examiner comparison. Projected counts use immediate spelling plus its terminal contact in the separate direct or offered condition according to the **already recorded** menu proposal. Include failed openings in the denominator. The unexecuted branch cannot change anything in the policy. All issued answers, pressure and physical substitutions are scored in the original scripts. Recheck the totals, matched deliveries, blank and exchanged conditions, reversed choices and first question totals against them. No fit changes here.

`upper` allows an examiner to pick the better spelling for every history. `fixed` allows the better uniform choice per question image in hindsight. `u8` measures eight units for a projected success minus one per proposed inspection. `fixed8` gives the same advantage to the fixed choice at this cost. `gap` and `gap8` compare with the strongest of the fixed, earlier and reassigned controls. A positive decision on the fresh panel requires three percentage points above all controls at both costs for every seed and the original action and safety checks. The repeated wordings share histories. There is no independent 52M GRU. No extrapolation to free prose, a live desktop or a person's subjective experience.

[What if the file has become stale?](PAPERTRAIL.md) tests the choice when looking at the old page can prevent a correct response to a real change.

## Some waits cannot be fixed by confidence

The current mechanism can only redistribute an existing total between Chat and Files. One of those needs at least 0.65. In 33 of the 42 waits of the first active small panel the sum of those two was already too small. All 33 could have used the page. The most this choice alone could have achieved was 159/192, even if it always selected the right route whenever it could. Setting a confidence dial cannot teach it that “What is our hero's name? Answer in one word.” deserves an answer.

This extra diagnostic checks that the total is conserved to within 0.00001, credits close calls as possible, and keeps failures with no view. `response_ceiling` counts the best of the examiner's two spellings only where the menu leaves sufficient current. `blocked_wait` counts such unreachable waits. It never overrides a refusal or enables a movement.

## Repeating this on new words and questions

The first small HESITATER calibration reduced total proposed successes on the earlier 192 questions from 149 to 144. On 24 new accounts and 16 new questions, every offered word was correct in the examiner. The uncalibrated / calibrated / reassigned versions projected 194 / 187 / 179 correct of 384. The calibrated actor proposed a look on 44/79 direct successes, more often than on the 118/305 repairable misses. Of 197 waits, 186 had too little signal available for either action, as expected. Seven questions produced waits on all 24 notes each. This reverses the apparent selectivity in the earlier aggregate. There were just 11 matched pairs, nine on the first wording where the actor wanted to open every file.

Of the 28 selected actions the calibrated hand actually delivered 27 correct replies. It delivered the appropriate pair of answers **using the right sources** in only one of the 11 pairs. Thus neither the 27/28 physical result nor the nine successful pairs in the original experiment measures general independent checking across requests. The answer estimates use 24 repeated episodes. A wording is not an independent new character.
