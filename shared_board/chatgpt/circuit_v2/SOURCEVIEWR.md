# SOURCEVIEWR • Learn when to look from the writer's own mistakes

One curriculum revision registered 2026-12-24 00:40:49 UTC after the three SOURCEVIEW fits and the first exam. Keep every original score. In all three first courses every authored-name turn was correct with teacher prefixes. The original reader also learned to look for a practised context around a name. The first actual desk panel permitted 16 answers using the right page under intervention, with zero inspections chosen. The original gates still fail.

## One change

Alter **the lessons**. Keep observation width, old writer, question projection and local reading projection, two objectives, Adam settings, update count, per-epoch exposure, three seeds, release and inspection thresholds, and accounting rules. No increase in depth or state. No new rental. Use the existing CPU trials and maintain 17 GiB free.

1. Generate 96 synthetic practice visits in eight batches of twelve per seed. Use the original disjoint practice role and tool pairs and a verified RATTAN linked author. Alternate immediate and interrupted requests. For half per batch use greedy proposals, for the rest use a fixed independent sample stream. The writer chooses its own words. The first ordinary caption remains a task. Save the state and ask four separate questions about the name, immediately and after an unrelated greeting. No answer supplied. Use the writer's actual first name and exact completion, including the end, to supervise risk. Count denied or failed openings. Never turn a draft without an observable name into a successful lookup. Use actual incoming text contacts, held author and provisional output on each question. Keep the teacher and future continuations out of all features. Save only locally and require fresh-process reproduction, including the question forks.
2. Use 768 such observations in place of 768 original practice observations, preserving the number of updates. Keep 3,200 other examples including the three kinds of report question and ordinary talk. For a subset of these, vary the owner wording independently of author state, as a training-only intervention against reliance on a particular wording or prior output. Never use the reserved desk name prompts as practice. Compare the bounded gate with a same-size GRU gate. Reuse the original 1,024-position budget. Vary synthetic names, context before and after a role, and where a character appears among distractions. The altered openings use new templates, with the original held location test unchanged. Analyse earlier-position errors separately.
3. On the first branch of an actual history reproduce unchanged PAGEKEEP's proposals and compare using SOURCEVIEW's unchanged arms and scoring. Use the original questions, timings, eight drafts and twelve alternative relationship probes per pair of drafts. Recheck the outcome of the original assessment after each panel. The source gate can look, use the report or use ordinary output. The estimate of need can still decline an offered look. Swap only **what** appeared in an inspection while comparing when it was requested. Neither the fact that a page exists nor its contents can enter the source gate before a request. For causal comparisons retain the first location rule under the new source decision where available. Record ordinary words spoiled by a new writing or inspection impulse. No general checking claim on an examiner intervention.
4. The [original pass lines](SOURCEVIEW.md) and test repetitions stand per seed. In particular, 28 of 32 name answers, four more than original, three lost on each page intervention, 90% opening locations, no other-skill loss, fewer than three other checks, no new quiet fault. Need-based selection requires four saved checks, no more than one answer lost and useful repairs above a matched uniform policy. Unfamiliar wording in these two development panels has already been observed. Add a transfer check on new phrasing before attempting promotion. No sealed cases.

I predict at least 16 of 32 name opportunities will prompt a learned check in two seeds and that all three practice courses will include mistakes answering a name. Even if the source gate learns, I expect a blanket preference for checking on most name requests to be hard to beat and the location threshold to remain in doubt. Removing self-names, old wording, or report questions to improve the apparent result is forbidden. A replay requires everything, including refusals and damaged replies. The hand is tested separately. No new physical or desktop credit here.

## Practice split correction and exact commands

Preflight stopped at the separation assertion. Each seed's new synthetic reading practice would have repeated six test names beginning with Lo. No lens or gate had trained on these examples. Kept the original generator and original reservation intact. [The fitting program](sourceviewr_fit.py) substitutes Qo for this onset in the **practice list only**. All three 1,024-row training decks now build and pass the complete name exclusion and uniqueness checks. The independent free-drafting preparation already in progress has no dependency on the location lesson and keeps its original hashes.

Use the CPU setup in [SOURCEVIEW](SOURCEVIEW.md). First reproduce its fits and both earlier evaluations, then for each seed and phase run

```sh
for i in 1 2 3
do
  for phase in collect verify
  do
    "$CPU" -I -B sourceviewr_collect.py "$H" "$i" "$phase" || exit 1
  done
  for phase in fit repeat
  do
    "$CPU" -I -B sourceviewr_fit.py "$H" "$i" "$phase" || exit 1
  done
  for p in repeat further
  do
    for phase in exam replay
    do
      "$CPU" -I -B sourceviewr_run.py "$H" "$i" "$p" "$phase" || exit 1
    done
  done
done
"$CPU" -I -B sourceviewr_scores.py
"$CPU" -I -B test_sourceviewr_public.py --public
```

Where the new policy would look, an extra diagnostic substitutes just the opening reader's previously measured response to that same inspection. On all other turns the diagnostic preserves the new policy's actual decision. No text, post or saved voltage is released.

## First verified desk proposal • seed one on repeat

One seed's 96 practice attempts produced 95 acceptable openings. With the real free replies there were 314 misses in 768 comparisons, after none in the original forced-prefix training examples. The revised location lesson recovered 163/256 on the location test against 139 before. This misses the target.

On the first four previously delivered stories, 16 related requests for the author's chosen name gave 9 exact free answers without an earlier report, 7 with the unmodified old system and 16 with inspection at every name question. Learned risk checked 14 times and got 16 right. Forced substitution of the first lens at the same decisions gave the same 16. The GRU choice got 14 correct. Risk also kept eight greetings and 16 quiet turns correct, with ten of 24 report answers. The four drafts reappear across questions. The independent unit is a draft, not each answer. Checking 14 times is extensive. The cost-matched estimate also predicts seven repairs, so the model has yet to show that it chooses **which** difficult name deserves a look. These are proposed answers from a calibrated earlier page. Actual typing of the answers and handling mismatched output still need testing.

## Both first-seed writing panels • much better at finding a name than a report

Eight drafts and four re-asks of each. In the first writer the earlier approach gave 17/32 name proposals. With learned inspection need and revised practice this rose to 32/32 from 28 inspections. Substituting blank pages gave 19 and other drafts 3. The GRU comparison got 30 from 24 inspections. Thirteen repairs relative to the blank condition, against 11.375 expected with matched checking frequency. All 16 greetings and all 32 silence requests survived. Relationship answers were correct 17 of 48. Always reading the page scored the same 32 names and caused 17 unwanted replies. The decision gate remains failed. In all three position checks 163 / 152 / 148 of 256 succeeded. [PAGETURN](PAGETURN.md) exposes what changes when it can inspect its own most recent submission during the whole keyboard visit.
