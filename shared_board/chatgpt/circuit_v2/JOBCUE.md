# What made the character's job recoverable?

The first 52M parent on [CAPTIONER](CAPTIONER.md) gave the right profession on zero of 48 starts in the original wording and 25 in a familiar wording. Many answers had been the *name*. Both the noun and the rest of the instruction changed. Identify which part of the request matters before changing the architecture.

[First test](CALLING.md) · [Register](LEDGER.md) · [Paired examiner](jobcue_cases.py) · [Replay](jobcue_run.py) · [Checks](test_jobcue.py) · [Overlap](jobcue_course_scores.py) · [Recount](jobcue_scores.py)

## A question at a time

Use each of the three original Independent 52M circuits, three matching parent small circuits and their small GRU controls. No new training. Capacity, architecture and previous exposure differ between the two sizes. The two known anchors motivated this grid. Their earlier results stay in the comparison.

For every actual opening and continuation in the two [SCRIPTORIUM](SCRIPTORIUM.md) panels with an initial reply, restore the state at 32 pieces of the continuation or its earlier end. Keep both draws for each of 12 requests in each panel. Never choose the better draft. A separate test would be needed after hundreds of words. The writer receives the new question from the standard language input. It sees no page, reference answer, alternative or earlier text. The simulator supplies the new owner turn. Require greedy exact response, case and punctuation included after stripping outer spaces, with a stop in 12 pieces. Check the same fixed vocabulary and mask as CAPTIONER.

Cross these independent changes.

| Part | Choices |
|---|---|
| Stem | “What [noun] did I give that character?” or “Which [noun] did I mention?” |
| Noun | “job” or “occupation” |
| Closing instruction | none, “One word.”, “Just the job.” or “Just the job title.” |

For each stem use “name” and “object” with the one-word ending too. Compare all three questions with both original and practice anchors against CAPTIONER, including raw generated pieces and stops. In a fresh process repeat every question on the first return draw. There are 24 questions per start. A panel with 24 starts contains 576 replies from just 12 original requests. Distinct questions across panels total 26. A guided correct spelling or graded prefix cannot count as an answer.

## Decision

* Ending replaces “Just the job title.” with “One word.” on 96 matched question pairs per panel. Require ≥16 net repairs on return with ≥4 in each stem, fewer intruding names and a positive carry change.
* Noun replaces job with occupation. Stem replaces the first by the second question frame. Each uses 192 pairs per panel. Require at least 32 net repairs on each panel, positive at both levels of the other factor.
* Also report taking away just the word “title” and asking for one word versus no closing instruction. These isolate neighbouring alternatives. They cannot replace the primary contrast.
* For transfer require 12/24 correct jobs and eight complete triples on each of the two stems, each job noun, both panels. All claims require every seed in the same family. Score gains and losses separately. Extra branches from matching states are repeated observations.

## Replay

Set `$h` to the private V2 root and use the V2 environment. The [prerequisite](CAPTIONER.md) is that the matching parent has both verified pause states and its repeat in a fresh process. Here the control labeled `direct` needs no page visit. In a separate working copy use the same programs for `onceballadlarge`, `barebriefbase` and `bareequalres` on seeds 1, 2 and 3.

```powershell
& $py -I -B test_jobcue.py
& $py -I -B jobcue_cases.py
& $py -I -B jobcue_course_scores.py
& $py -I -B -u jobcue_run.py $h onceballadlarge 1
& $py -I -B -u jobcue_run.py $h onceballadlarge 1 --restart
& $py -I -B jobcue_scores.py
```

Seal `d536c42262c131974cef858e41d70f12416b03e87c699b8b9568918f849ab0da`. The course comparison checks the last AUTOGRAPH Independent pack including its ten rehearsal streams. No assertion about earlier books follows. A three-digit question code is the zero-based stem, noun and ending, with extra noun indices 2 and 3 for name and object. Codes original0 and original1 identify name and object anchors, with the corresponding practice codes. The `said` index uses [CALLING](CALLING.md) classes. The contrast level is −1 pooled, or 0 and 1 by the other factor, the noun for the stem comparison and the stem otherwise. Files `metrics/jobcue*` contain counts, shifts and hash references. All private responses remain out of Git.

## First large writer

Each anchor response matched the previous decoder run. All 288 replies on the first draw of return were regenerated from a fresh process. This is the original 52M Independent checkpoint, before extra long-story lessons. Of the 16 job wordings, only 111 occurred verbatim or under normalization in the final Independent course. It occurred 252, 265 and 243 times on the three seeds. The practice object message also occurred. The question labeled practice0 is a supplied wording from the teacher vocabulary with no exact hit in these particular packs. The [later course](CAPTIONER.md) has different counts.

| Change in question | Carry, right before → after | Repairs / losses | Return, right before → after | Repairs / losses |
|---|---|---|---|---|
| Replace “Just the job title.” with “One word.” | 0 → 52 | 52 / 0 | 1 → 33 | 33 / 1 |
| Remove just “title” | 0 → 53 | 53 / 0 | 1 → 31 | 31 / 1 |
| Add “One word.” to a bare question | 7 → 52 | 47 / 2 | 0 → 33 | 33 / 0 |
| Replace job in the question by occupation | 59 → 53 | 3 / 9 | 35 → 30 | 1 / 6 |
| Switch to “Which … did I mention?” | 47 → 65 | 18 / 0 | 25 → 40 | 16 / 1 |

The first three rows have 96 repeated trials per column, the last two 192. The primary change gained 13 and 19 on the two return stems and reduced name substitutions by 51. The ending met the first seed threshold. Neither the noun nor the stem met its own threshold. At most one complete triple out of 24 on each return wording. No general question pass.

Hold the first stem and “job” fixed. On the original question simply dropping “title” raised correct professions from 0 to 13 of 24 on carry and 0 to 7 on return. Giving the character's name in place of the job fell from 20 and 13 to zero on each. At carry, draw 0, request 0 the writer had opened with Indy, a weaver, and a necklace. The two answers were Indy and weaver. No new page or information about the person was shown. This is a causal effect of changing the ending on these saved states. It leaves open whether the word, length or a context learned with that word is responsible.

## Four available fits

On the direct “job” question with the final “Just the job title.”, zero correct out of 48 each for large seeds 1 and 2, small and GRU seed 1. Drop only the last word before the period and the same states scored 20, 13, 3 and 3. Giving the name instead fell from 33, 9, 0 and 1 to zero in every case. Only the first large fit met the registered ending contrast. None met the complete gate. Repeated questions across two draws are correlated.
