# Does the word I am about to say sound familiar?

[Register](LEDGER.md) · [Currents](resonance_cell.py) · [Paired controls](resonance_measure.py) · [Scoring](resonance_scores.py) · [Checks](test_resonance.py)

[BYHEART](BYHEART.md) only heard the first piece of a proposed reply. Two names can begin the same way. Here the writer gets to finish the first word in private before deciding whether it needs to look back.

**This is a test using recorded language.** The first unassisted word comes from the same writer's own greedy output. That recorded preview is extra computation and an optimistic timing assumption. The already measured direct and inspected continuations are alternatives. The examiner charges an inspection fee and counts the selected reply. No transcript, unseen alternative, success flag or correct spelling enters a decision contact. A live circuit would have to form the unspoken word, decide, and regenerate or continue without contaminating the memory. [The desk experiment](PAGEMATE.md) is separate.

## The electrical signal

Use 64 fixed signs per letter. For the first letter initialise the 64 forming voltages to ones, then on each letter rotate these values by one and multiply by the signs for that letter. At a nonletter or turn end, mix the completed word into a second 64-current trace with a retention factor of 0.96. A stream of separators makes no deposits. Use the same rule for every emitted word, including acknowledgements. No owner's words or assigned name slot. This alphabet, case folding, word boundaries and the choice of the first word to consider are hand built. They favour a task where a sentence is supposed to start with the name. Longer stories, articles and pronouns are still open challenges.

Compute the cosine between the earlier trace and the candidate word. Close the unspoken word on the first nonletter following a letter, stopping at 16 characters at the latest. Record empty and truncated probes. Use the old seven inputs, the cosine and seven products, with a bias. Fit the signed inspection contact on the 336 prior practice outcomes per actor using the original paired outcome difference minus 0.10 per inspection, practice standardisation, ridge one, unpenalised intercept, strict positive threshold. The disclosure of direct and page answer grades is for training and evaluation only. All three electrical and small GRU seeds are independent fits. The larger circuit had different pretraining.

* First-letter control reads the same prefix and times the same boundaries. It keeps only the first letter at write and read. The rotation control misaligns the query by 17 coordinates. Compare peak and interactions, seven original features, first-piece trace and always or never opening the file. Reproduce the old fits, answers and choices exactly.
* For transfer exchange only the earlier word trace between openings, or make a sham copy. Score the unchanged access decisions with the +40 release as a second panel. No refit.
* Control for the inspection rate separately per question and panel. On paired openings with different names count directional choices separately from correct repairs. The primary 192 cases ask for a name immediately or later, an explicit continuation or a natural continuation. Earlier harms, hypothetical changes, genuine changes and object answers remain in the 336 total. Panels are disjoint from this practice and known from previous diagnostic work.
* A strict opportunity requires a direct miss and blank miss, a correct inspected answer and a matching switch on the exchanged draft. For each compare its familiarity to the direct successes on that same question and panel. Repeated comparisons and repeated questions about one opening are dependent. The registered joint gate includes the original discrimination, net benefit, control and safety tests, plus two replies of utility above both the piece and first-letter controls.

## Results on the original release

The first column of figures is the fraction of comparisons in which the opportunity had lower familiarity than the success, counting ties as half. The remaining answer counts are on the 192 primary questions. Last column counts new stale answers after actual changes in the separate 48 questions.

| Actor and seed | First letter → word | No page | Seven only | Piece trace | First letter | Word | Repairs / harms | New stale |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Small 1 | .31→.95 | 77 | 84 | 84 | 87 | 92 | 16 / 1 | 13 |
| Small 2 | .74→1 | 61 | 61 | 61 | 61 | 66 | 6 / 1 | 7 |
| Small 3 | .61→.98 | 71 | 72 | 72 | 72 | 72 | 2 / 1 | 7 |
| GRU 1 | .59→1 | 33 | 41 | 41 | 41 | 41 | 8 / 0 | 1 |
| GRU 2 | .37→1 | 47 | 50 | 51 | 51 | 53 | 6 / 0 | 13 |
| GRU 3 | .68→1 | 16 | 17 | 18 | 19 | 19 | 3 / 0 | 7 |
| 52M 1 | .70→1 | 132 | 130 | 130 | 130 | 130 | 0 / 2 | 6 |
| 52M 2 | .45→1 | 170 | 161 | 153 | 165 | 157 | 3 / 16 | 41 |
| 52M 3 | .79→.95 | 166 | 170 | 170 | 170 | 170 | 5 / 1 | 22 |

In all 3,024 original held replies, the prefix check read 14,508 characters in total. No prefix reached the cap or lacked a word. Both predictions held. The primary ranking improved on all three small circuits, and no large writer passed. No writer qualified under either release. The first two small circuits gained over the seven-signal rule on the primary questions. All small and GRU writers got zero actual changes right without the page. The 52M writer has the most to lose from stale text. Seed two went from 36/48 to zero correct changes and accepted 41 old names where its own unassisted reply had not. The same writer improved from 15 to 42 correct when a change was merely imagined. Those queries use the same final wording.

## Two drafts under the same request

Of the pairs which had one correct and one wrong direct answer with both valid, different names and required acknowledgements, the small circuit had 11 / 5 / 14 across the three seeds. The wrong answer was less familiar in 11 / 4 / 11, tied in 0 / 1 / 3 and more familiar in none. The learned contact decided to check only the wrong forecast in 7 / 1 / 3 and only the correct forecast in 0 / 0 / 0. Only 2 / 1 / 0 selective repairs met the strict control. Lower familiarity is a signal, not a guarantee a look will help. The analogous GRU comparison favoured the wrong forecast in 18 of 20 with two ties. On the large circuit the corresponding counts were 19 of 33, one tie, 13 reversed. The table above answers a different question because it compares **repairable** failures with many direct successes, including across prompts.

## Replay

Use the local [MARGINALIA](MARGINALIA.md), [MARGINALIAR](ENDMARK.md) and [BYHEART](BYHEART.md) archives with one numerical thread. The 24 CSVs repeated with digest `ef9078507735e597eabe27f93e6d0fc37e87123b71c0aba07449b94da5961fe6`. Public tables provide the settings, fitted contacts, outcome receipts and per-decision measurements. The drafts and underlying language weights stay private.

```powershell
& $py -I -B test_resonance.py
& $py -I -B resonance_scores.py
```
