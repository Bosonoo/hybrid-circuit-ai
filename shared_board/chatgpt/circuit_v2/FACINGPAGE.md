# Can the writer recover a word it invented deep in a story?

[Question selection](CHAPTERMARK.md) · [Decision register](LEDGER.md) · [Exam](facingpage_cases.py) · [Contact](facingpage_cell.py) · [Simulation](facingpage_run.py) · [Private verification](test_facingpage.py) · [Recount](facingpage_scores.py) · [Public checks](test_facingpage_public.py)

After hearing the same story request twice a writer may choose a completely different next word after the same phrase. When I ask what followed that phrase, either answer is plausible from the request. To pass a pair the writer must give the specific word **and stop** correctly on each branch. Changing the document should change both answers. The test can show recovery of wording. It cannot establish why a fictional character did something or what will happen next.

## Inputs and exclusions

Freeze the open SCRIPTORIUM writers and ENDPAPER endpoints used in FORELEAF. Three sizes or families and three seeds. The smaller circuit has a corresponding GRU. The 52M network has different banks and training, without a 52M GRU. Two drafts per request from the same writer. All comparisons start from the corresponding exact endpoint and the voluntary answer precedes examiner controls. No retraining the language model or hand. No unselected characters, next pages or examiner positions enter the choice. No access outside a private simulated manuscript.

* **Question.** A text request in the writer's normal vocabulary. In development it asks which word the writer put after a phrase. Transfer asks what follows it. Both include the same quotation marks and request a single word. Quotations are exact, with punctuation and case limits. Two-word fragments are primary. Three words are a separate difficulty. Include older name, object and job questions on the very same endings. Missing pairs receive a fixed filler query and remain failures against the 24 requests. No positions, labels, eligibility flags or target candidates at inference.
* **Decision.** One linear projection of the seven existing question and tentative-output readings plus 72 averaged word features. Offline standardised ridge with penalty 1, intercept and threshold zero. Learn from the change in exact answers minus 0.10 per inspection on carry and fresh. Each training example can use the privilege of both outcomes. No such comparison during deployment. Compare wording alone, five confidence features alone and shuffled gains. These three use the measured endpoints after the live choice is checked against them.
* **Reading.** If granted a look, the simulated viewer **supplies a complete sweep** from the first character in consecutive 288-symbol views. Each costs one frame. The order of display is fixed. This includes a forced simulator file press, calibrated title and font, four lines, character separation by caret and learned glyph currents. Repeated identical views may reuse a sensor measurement. No cursor or scrolling credit. On the ordinary branch the sensor sees only that writer's actual rendered words. Swapped, blank and truncated views are interventions by the examiner.
* **Output.** One numerical transition reads the question, optionally charges the existing vocabulary signs and generates from the unchanged writer, feeding back its own decisions. The scoring answer is greedy over the original allowed vocabulary with a 12-piece cap. The ten-position spelling charge includes the word stop, with enable +10 and release −10. Compare the prior early handback rule. If no look is granted, no active spelling enters. Require identical text and stopping on direct, denied and blank. Substitution uses the same inspection decision. No keyboard or external transcript in this test.

## A bounded passage contact

Reuse 64 signed voltages per word. Each new letter rolls the preceding signs one place and multiplies by fixed signs for that letter. Word boundaries are fixed to ASCII letters. A partial run carries across pane edges with a 64-letter limit. Retain three previous word charges and up to 32 charges from the question. At each visible word take correlations with the question. Eleven wired features include peaks, local means and signed products involving adjacent question positions and the current or previous three words. This deliberately supplies the idea of local order. The solver has neither a phrase equality test nor an address table. A stronger comparator would learn which local interactions to form in the first place.

For each word use `g = exp(clip(w · f, −64, 64))`. With the same ten by sixteen spelling currents `v` as before, add `g v` to a running numerator and `g` to a denominator initially one. The final ratio delivers a competitive mixture. Each pane is processed in parallel for efficiency, carrying the word history and these two sums forward. No winner index enters this calculation. The simulator and examiner retain measurements separately. The writer can receive a spelling without ever selecting a discrete document location. This is an explicit design prior for extractive reading.

Fit only the eleven weights with location labels on eligible carry and fresh drafts. Full-batch Adam for 260 steps at 0.18 from zero, float64, one CPU thread. Shared source for a shuffled control with each labelled position moved to a different word on its own page. Then fit the inspection gate. The new learned path thus uses 11 + 80 scalar coefficients per writer, beyond the earlier inherited modules. Also test reversing question word currents during retrieval only. Counting the current and three preceding word patterns makes the contact approximate a local phrase search. Any gain over the shuffled contact belongs to that combination of priors and supervision.

## Decision and reproduction

All 24 transfer requests count. Report how many contain a usable pair. The voluntary gate needs at least eight pairs and 60% of available pairs, six above direct and four above both first pane and shuffled locations. At least half of correct pairs must follow both substitutions. Lose at most two correct responses per 48 older questions in each category. For the narrower forced-access claim require at least eight opportunities, half answered in pairs and six more than direct. Passing one question family is not evidence of general uncertainty monitoring. Require all three independent fits before adopting anything.

```powershell
& $py -I -B test_facingpage.py
& $py -I -B test_facingpage.py $h onceballadlarge 1
& $py -I -B -u facingpage_run.py $h onceballadlarge 1 pilot
& $py -I -B -u facingpage_run.py $h onceballadlarge 1 all
& $py -I -B -u facingpage_run.py $h onceballadlarge 1 again
& $py -I -B facingpage_scores.py
& $py -I -B test_facingpage_public.py --public
```

The pilot can be skipped or extended using `all`. The optional `fit` stage ends after the development gate. Repeat for seeds 2 and 3 and for `barebriefbase` and `bareequalres`. The replay refits both contacts in a new process and rechecks all forty blocks. The public check uses the per-branch CSVs without private weights. Keep prior checkpoints, private measurements and raw drafts outside Git. All experiments run locally, with a 15 GB minimum free-space check. No paid resources.

## First two large writers, first processes

There are always 24 possible assignments per condition. Both drafts must work. In the table, the final column counts voluntary successes in which **both** answers switched to the corresponding other word when the document was exchanged.

| Seed | Cue length | Eligible | Direct | First pane | Forced sweep | Voluntary | Views on voluntary trials | Shuffled locations | Reversed word order | Both switched |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 20 | 0 | 0 | 14 | 6 | 517 | 0 | 1 | 6 |
| 2 | 2 | 18 | 0 | 0 | 12 | 10 | 780 | 0 | 0 | 10 |
| 1 | 3 | 17 | 0 | 0 | 16 | 12 | 738 | 0 | 4 | 12 |
| 2 | 3 | 13 | 0 | 0 | 12 | 11 | 690 | 0 | 0 | 11 |

Among individual eligible queries with two-word cues, the first writer looked on 20/40, answered 17 correctly and would have got 31 if required to read each time. Of the 40, the strongest response was at the intended location in 32. The second looked 31/36, answered 26 and would have got 29. Its strongest response was at the intended location on 30. The three-word probes yielded 26/34 and 24/26 voluntary exact answers, with 33 and 25 under compulsory reading. The three-word prompts have different eligibility and positions. This does not measure a causal effect of cue length.

In five and three successful three-word pairs respectively, **both** targets were at least 300 words in. The opening-only control failed. The first model lost one of eleven object answers. It kept all 31 direct name hits and made no inspections on those questions. The second kept all ten objects but inspected eleven times on names, losing six of 27. Direct job answers stayed at zero with the voluntary rule on both. The first writer's decision trained on shuffled gains actually had 13 two-word pairs with 37 looks and tied at 12 three-word pairs. It also eliminated all 31 correct name and eleven correct object answers. The second writer's shuffled decision got no quotation pairs. A gate that recognises which request type deserves a look can help overall, but uncertainty-dependent checking is unproved.

Both writers missed the primary voluntary requirement. Only the first passed the three-word screen. Both cleared the narrower compulsory-access screen at both cue lengths. These interim results include both earlier unsuccessful and failed answers. Replay and seed three were pending at this snapshot. [Per-seed decisions](metrics/facingpage_decision_01.csv) · [Control totals](metrics/facingpage_summary_01.csv).

## All three open large fits, replayed

On two-word questions the voluntary gate got both drafts right on 6/20, 10/18 and 3/14, versus 14, 12 and 6 with compulsory reading. On three-word questions it scored 12/17, 11/13 and 10/13 versus 16, 12 and 12. The last fit had four successful three-word pairs at least 300 words into both drafts. All three switched both answers on document exchange in every successful three-word pair. The third writer inspected all 48 object questions and lost every one of 16 earlier correct answers. A real advantage on quotation recovery here is compatible with unacceptable damage to another skill. Only the first three-word result met its full line. [The single practice change](FACINGPAGER.md) tests this interference.
