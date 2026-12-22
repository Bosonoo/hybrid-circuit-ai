# Can a link between nearby words resolve the speaker?

[BOOKRACK](BOOKRACK.md) failed the question reversals. Its two-rate contact could increase a word's influence near the end of a question. Its contribution was always independent of the nearby words. Here the second set of 4,096 connections requires two pieces to co-occur. The first set still sums individual words. All 384 practice questions, the label set, ridge, bias, vocabulary, number of fitted coefficients, spelling reader, controls on the writer and original checks are unchanged.

At each word, keep up to three earlier words of the cue in a temporary buffer. Form pairs of the current pieces with those in each earlier word. Each pair and distance have a fixed address and sign with projection seed 8311009. Add the signed contribution scaled by 0.76 to the power of distance minus one and divided by both piece counts. This increases transient computation, with collisions possible. The comparison arm sorts the two indices before making each connection. It keeps the same distances and can respond to nearby co-occurrence independent of order. In tables `ordered` denotes the directed link, `uniform` the symmetric link, `shuffled` the directional link trained against permuted labels. The control with the original unordered counts is in BOOKRACK.

The extra set contains eight new reversed frames and four plain frames per role, plus 24 new no-view instructions. This uses the same conflicting page contents with new phrasing. Apply every original gate on both cue sets and retain the natural four-question groups. Require the gain of four correct source pairs and two correct free pairs over both former contacts on the old challenge, and over the symmetric control on both. Without the latter, a gain cannot be attributed to direction. Restart all 672 ordered replies in a new process. Tests check held cues, symmetry, signed sums and the number of learned coefficients.

## First large fit, seed 1

Both local links got 384/384 practice. Directed links achieved 15/24 then 18/24 both-way selections, symmetric links 19 then 20 and shuffled labels 5 then 5. The ordinary cue pairs scored 12/12 then 8 for directed and 12 then 6 for symmetric. Idle scored 23/24 then 24 for directed and 24 then 24 for symmetric. The predicted improvement over the old timing trace held. Direction failed its own comparison. The fresh symmetric result meets the numerical paired-source threshold in isolation. No language or desktop pass follows from those choices.

```powershell
& $py -I -B test_bookrackr.py
& $py -I -B -u bookrackr_fit.py $h onceballadlarge 1
& $py -I -B -u bookrackr_fit.py $h onceballadlarge 1 --restart
& $py -I -B -u bookrackr_run.py $h onceballadlarge 1
& $py -I -B -u bookrackr_run.py $h onceballadlarge 1 --restart
& $py -I -B bookrackr_scores.py
```

Use the same actors and seeds as BOOKRACK. The answering runs depend on the restored BOOKRACK controls. [WORDLENS](WORDLENS.md) tests whether the trouble persists once the examiner gives the writer the right page.

## Important correction to response execution

The first response file `bookrackr_run.py` bound the fitted weights to the old independent-word policy. On the original conflict set the actor chose zero correct opposing pairs even though the validated calibration got 15/24 (directed). This trial is retained as a failed integration under `bookrackr_invalid_*`. Never use those choices as the revised reader. The separate fit, calibration and forced-source controls are unaffected by the proposed choice.

The corrected file `bookrackr_play.py` imports the same contact as the fitter. It asserts the identity of the two modules and matches every direction on every paired question against its calibrated choice before scoring. Where the failed files exist, require identical controls on every independently forced page including the outgoing recurrent state and observed screen. Run the commands above for the fit. Use the following for corrected responses instead of the old response commands. The old response run was made for the first 52M seed only. It remains the source of the independently forced pages used by WORDLENS on that fit.

```powershell
& $py -I -B test_bookrackr_play.py
& $py -I -B -u bookrackr_play.py $h onceballadlarge 1
& $py -I -B -u bookrackr_play.py $h onceballadlarge 1 --restart
& $py -I -B bookrackr_play_scores.py
```

## Corrected 52M response, first seed

The replay verified all 672 directional answers, calibration choices and shared controls. With the earlier conflicting questions the directed contact answered both names in 4/24 pairs. The symmetric one achieved 6. Both got zero complete occupation pairs and zero complete object pairs. With the extra questions, 5 versus 6 complete name pairs, zero occupation pairs and one object pair each. Giving the right document directly produced 6 and 7 name pairs, zero occupation pairs and zero then one object pair. Page selection alone could not fix the replies.

At the actual writing endpoints both contacts got 92/192 earlier and 93/192 reworded replies. Three and zero endpoints passed all four forks. The earlier 92 consisted of 40 names, 16 occupations, 14 objects and 22 lines. After rewording these were 39, 4, 28 and 22. Denying a view gave 60 then 64 overall. The learned selectors tried to look on all 192 in each block. The choice and paired-answer gates failed. The opening branch is especially weak on the object other than the name. [INKSTOP](INKSTOP.md) tests whether releasing a correct spelling is part of the difficulty.
