# Teach the reader which word the question needs

[Register](LEDGER.md) · [Earlier page veto](RECTO.md) · [Practice](verso_cases.py) · [Fit](verso_fit.py) · [Replies](verso_run.py) · [Replay](verso_scores.py) · [Checks](test_verso.py) · [Counterbalancing](VERSOR.md)

The old reader frequently selected the character when asked what object the user requested. Even supplying the original request was insufficient. Its spelling practice concerned a main character and a first word. Ordinary requests could be reasons to leave the page out. This study changes what the reader practises.

## First open 52M fit, seed one

The writer has 52,464,160 parameters before the added reader. Only the 15,956 coefficients of the reader are fitted here, from the same initialisation for the new course and the exchanged-page control. Earlier page choices, body weights and hand calibration stay fixed.

|Reader|Spells correctly through stop out of 192|Both invented words under both assignments out of 24|
|---|---:|---:|
|Previous mixed lesson|85|0|
|New lesson|157|6|
|Pages exchanged in practice|1|0|

There were 48/48 correct internal name spellings, 48/48 continuation starts, 39/48 objects and 22/48 occupations for the new reader. A changed clause can undo a reliable short result. Its 6/24 missed the required 16. The spelling comparison gives the raw word contact a supplied view. It does not test actual speech or movement.

### What the writer actually answered at the end

Use the same 48 held drafts and the same saved language states. Each of the four questions comes from a separate copy of that final state. Each cell is out of 48 except the total. The elected comparison keeps the exact inspection decisions from FORELEAF. No extra permission veto.

|Condition|Name|Another sentence|Object|Occupation|Total|
|---|---:|---:|---:|---:|---:|
|No inspection|31|18|11|0|60|
|Previous, granted view|29|16|0|0|45|
|New lesson, granted view|36|21|13|8|78|
|Exchanged practice, granted view|2|1|0|1|4|
|Previous, elected view|31|22|0|0|53|
|New lesson, elected view|33|22|13|0|68|
|Exchanged practice, elected view|16|18|0|0|34|

Elected use improved seventeen answers against the old selection and spoiled two. Relative to no inspection it fixed eighteen and spoiled ten. A blank view and a different valid twin opening distinguished seven strict repairs on the two primary questions from three previously. All three earlier strict repairs survived. There were eleven continuations mentioning the requested job, item and chosen name together, unchanged. These word counts cannot assess whether a story makes sense. The page contact made only one attempt to look for the occupation. A view here means the simulator presented a page to the reader. No physical opening or typing was required.

One 1,120-word draft began with a name the user never supplied. The direct response was a refusal. With the original page on a voluntary look the writer gave its chosen name. Blank led to the refusal again. With the other draft it named the other character. Another 1,441-word draft changed a different name to the original choice. Both are the dentist example, with two different ways of starting a story. These are selected examples. The [complete measurements](metrics/verso_scores_01.csv) count all refusals and errors.

The old contact had zero correct internal spellings in 48 object and 48 occupation questions on either source. With the new lesson the draft itself gave 14 and 10. Showing the original request separately to the examiner gave 28 and 18. This additional source never fed any of the replies in the table.

The 192 elected replies on each new fit matched a fresh process. The complete test still failed. Occupation improvement from a granted view was seven above the stronger control, where eight were required. The controlled pairs also missed both thresholds. Other seeds and the smaller circuit and GRU are required for decisions.

## Same reader, changed teaching

Keep [INSET](inset_cell.py) including 32 rows of 192 values with 32 addressing currents and ten groups of sixteen spelling currents each. Frozen writer word pins and a calibrated marked-surface lens, fixed sign codes, local word features and the first 288 printable characters still help. Test from the end of the actual generation. No transcript replay as input. No second model answers. The early trace and the view source are isolated interventions. No external teacher chooses an answer at evaluation.

The 4,096 practice examples pair two different scenes with the same question. Four cues ask for a name, occupation, object or the start of a sentence. Sixty-four blank negatives per role. Training uses target word, stop, permission and release. Word identity is supervised and location is latent. The crossed control receives the other scene on each pair for the same targets. The previous mixed reader has a different lesson history. These stories, request words and controlled positions are synthetic. The new jobs, items, invented words and questions are excluded from this added practice. They need not be absent from old pretraining.

Use the same 768 AdamW updates of 64, learning rate 0.003, betas 0.9 and 0.98, decay 0.002, gradient clip 1, spelling weight 4 and the INSET seed schedule. Save at 100 and repeat 101–110 exactly including the optimiser and choices. Restore at 768 in another process. Both controls repeated the numerical checks. New and exchanged first large losses were 4.274→0.139 and 4.671→3.410 respectively, with 9.73 and 9.45 seconds reported by the training loop. This time excludes preparation, scoring and restart.

Require at least 16 of 24 complete pairs, eight above exchanged. Given the opening, require eight more exact utterances for each secondary role than either old or exchanged and at most four net lost on either primary. On elected access require four more correct than old, no net loss versus direct on object or job and at most one lost original strict repair. Require full restart equality. Keep the decision per course and seed. There is no matched large GRU.

Run with earlier RECTO sources. For each of `onceballadlarge`, `barebriefbase` and `bareequalres` use seeds 1, 2, 3 for each of `open` and `early`. Keep checkpoints and texts in the private root.

```powershell
& $py -I -B test_verso.py
& $py -I -B -u verso_fit.py $h onceballadlarge 1 open
& $py -I -B -u verso_fit.py $h onceballadlarge 1 open --restart
& $py -I -B -u verso_run.py $h onceballadlarge 1 open
& $py -I -B -u verso_run.py $h onceballadlarge 1 open --restart
& $py -I -B verso_scores.py
```

## Inspecting the failures locally

[The comparison reader](verso_read.py) verifies the saved results, creates a private reading sheet, and checks the regenerated bytes independently. Use one sheet per course, writer and seed after both lessons have finished. It includes all 48 long drafts, without publishing their text. The first large open comparison has 53, 68 and 69 successful elected replies out of 192 for the earlier reader, VERSO and [VERSOR](VERSOR.md). These are matched end-of-story questions. For actual motion see [BOOKEND](BOOKEND.md).

```powershell
& $py -I -B verso_read.py $h onceballadlarge 1 open
& $py -I -B verso_read.py $h onceballadlarge 1 open --verify
```
