# If the violin travels, where does it end up?

A question about an object can require more than keeping the last noun. The story first puts one violin in one case and then in another. The cases go to different places. In half the histories the violin was taken out before departure. An observer can miss that decision. Can the same stored state supply eight answers, including the place the observer expects?

[Registration](LEDGER.md) · [Generator and scoring rules](violin_cases.py) · [Independent simulation](test_violin.py) · [Execution](violin_run.py) · [Verification](violin_grade.py) · [Numeric tables](violin_scores.py)

## Cases

Cross all six binary variables. Independently change which case is mentioned first, which held the instrument first, where each goes, which journey is described first, removal and whether the observer saw the last decision. The observer saw the previous transfer, knew the travel plans, expected no further changes and gets no other news. Sixteen histories separate reality and observer expectation. All roles and case changes are synthetic. Each history has two descriptions. One adds unrelated cargo, an imagined journey and a false report. Use two wordings of every question. The four versions reuse the same 64 worlds.

The eight questions ask for the first mentioned colour, first actual container, last case used, current container or none, actual place, observer belief, red case destination and the counterfactual place if the violin had stayed in the first case. In an examiner-only control the first and last relevant word, or most frequent with first occurrence breaking ties, have access to the *kind* of answer. The actor does not. Also ask the sixteen questions with the entire story absent. A successful answer must freely produce the right word before the twelve-piece limit. Ignore outer whitespace, capitalisation and a single trailing period. Report literal matches too. Count a first-piece rank after generation, with ties, independently of full answers.

The [three Independent writers](AUTOGRAPH.md) receive a direct text message. Use the existing mask, speaker and stop contacts and greedy decoding. Save the numerical state from the prefix, then independently submit each query as the end of the same message. The joined input must exactly match the unsplit tokenisation. No extra turn, parallel answer list, question token from the examiner, page or action. The first batch for each telling is serialized and verified after reload. Repeat four batches of replies, 48 answers plus the 16 missing-story controls, in a fresh process. Full checkpoints and output strings stay outside Git.

## Gates and first failure

Require 48/64 complete eight-answer worlds per version, 40/64 across every version and at least 75 percent of changed pairs answered correctly on both sides per active factor. Report the travel-order invariance separately. Swapping mention and chronology together also gives a word-count-matched control. All three seeds must meet the gates. This is a development test of the language state. No operating system or picture is involved.

First 52M writer got zero of 512 on each version. On ordinary text 408 replies were single words and none were of the right kind. The first expected piece was among its five leading outputs in 31/512. No successful complete history. On the first small circuit all four groups were zero too. Both repeated selected checks after reload. A plausible-sounding answer or a retained name does not establish that the writer models events. [PORTAGE](PORTAGE.md) is the planned practice comparison.

```powershell
& $py -I -B test_violin.py
& $py -I -B test_violin_grade.py
& $py -I -B violin_cases.py
& $py -I -B -u violin_run.py $h onceballadlarge 1 test
& $py -I -B -u violin_run.py $h onceballadlarge 1 restart
& $py -I -B violin_scores.py
```

Repeat the two actor commands for `barebriefbase`, `bareequalres` and `onceballadlarge` over seeds 1, 2 and 3. The small circuit and residual GRU have similar size. The large model differs in previous practice, recurrence and capacity. There is no matched large GRU. The six fixtures include a separate simulation and a deliberately perfect synthetic answer sheet to test the examiner. That sheet is never given to a writer.
