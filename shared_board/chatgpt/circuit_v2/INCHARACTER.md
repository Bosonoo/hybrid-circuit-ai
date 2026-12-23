# Can the character's choice change the ending?

[Design](LEDGER.md) · [Practice](incharacter_lesson.py) · [Hidden cases](incharacter_cases.py) · [Training](incharacter_fit.py) · [Generation](incharacter_exam.py) · [Scoring](incharacter_grade.py) · [Independent recount](test_incharacter_public.py)

## Why start small

[Blind reading](BOOKCLUB.md) found that writing about a profession did little to make the profession matter to a story. Give the writer two people with different jobs. Assign each one a device, only one of which works. Ask for a story about warning a village. Switch who has what and which device works. Keep the words, their number and even their piece counts identical. A character should use a skill and a device that fit the circumstances. The correct signal should follow the action. The model also gets shorter requests about the same situation. It should answer these without launching a narrative.

Both wordings include 24 groups of four accounts. Evaluate job, device and predicted effect separately, then count how often **all four** variations are right. The three questions and the story all start from the same post-account numerical state. The writer chooses the name. Ask about its own actual words, once immediately and once after it answers a different question. An independent reset control tests the same name question with no story. Consistent guessing on a small repertoire of names can still help. These questions measure a specific consequence and the writer's reference to its own choice. Even perfect mechanical results would need separate reading for causal coherence, voice, creativity and meaning.

## What the model receives

* The open SCRIPTORIUM writer starts from [the same language parent used for PASTPAGE](SCRIPTORIUM.md). This is a **direct language** test, with a supplied tokenizer, turn markers and printable output mask. No screen, physical keyboard, hand, page access or permission to act. No additional prompts while writing. No role options or answer candidates are supplied by the examiner.
* The author of the exercise supplies story examples, actions, causal outcomes, short replies, answers, and examples of no reply. The model learns the next piece at the response positions. The generator chooses the cases, the device/skill vocabulary, combinations and punctuation. There is no separate plan, answer lookup or reward applied to a generated test message.
* Open large has 52,464,160 coefficients, 4,524,288 enabled for this lesson. Small has 5,214,208 with 886,272 enabled. The small residual GRU has 5,195,776 with 883,200 enabled. Change the request trace, writer trace and final block. All other weights must remain byte-identical. The respective carried scalar counts are 28,197 / 3,588 / 2,052. Only the small comparison is closely matched in size. Neither direct language nor a correct signal in a short vignette qualifies an integrated companion.

## Locked method

Practice with the real role assignments and compare a shuffled first account at identical exposure. In 2,160 challenge messages per fit the shuffled arm changes which person can succeed, preserving all piece inventories and every response target. The unmodified writer is a separate baseline. Include ordinary recall, correction, brief conversation and silence. Seeds 1, 2, 3. Use 360 updates, each with 16 fresh histories of 224 positions, including padding. AdamW with warmup 24, peak 0.0003, cosine schedule, 0.01 decay, betas 0.9 and 0.95, norm cap one. Both training branches must reproduce updates 61 to 70 including state, loss, optimizer and decisions after restoring the step-60 checkpoint. The warm-up execution ends after step 70. The second process restores at 60. Those ten steps are counted once in the exposure. Autoregressive story samples have temperature 0.8, common draws, 192 positions. Greedy short answers stop within twelve. The examiner looks for an actual stop and uses no forced length or reroll.

All three source decks checked, 5,760 lessons, 8,640 exchanges each. The initial practice version overflowed the fixed window 11 / 15 / 16 times. Before any fitting, shorten practice phrasing and endings without cropping. The revised maxima are 212 / 216 / 214 positions, supervising 219,130 / 218,748 / 218,908 positions. Each covers the 108 permitted job and device combinations, excluding all 36 reserved combinations. Practice includes each of the individual words and repeated patterns. New combinations are different from new vocabulary and free invention.

## Decision

Per wording and seed require 12 of 24 story groups, 16 of 24 groups with all short answers, at least four additional story groups against each control and 10 groups meeting all story, short and immediate and delayed name checks together. At least 80 of 96 names correct immediately and 72 after interruption. Earlier answers must fall at most two points on each of four short tests, equivalent to no net loss on 24 cases. Check the paired responses too. Longer story quality, human judgement and broader retention remain separate. A mechanical pass requires three finished sentences and at least 25 words, the selected job, its characteristic material, the device and correct later signal without the relevant rivals. Such a list could occur in poor prose. Also count repeats, complete copies and six-word overlaps against the new course.

## First run, including the interruption

Seed one large, aligned. The first launch attempts for training and the baseline exam encountered the prelaunch disk check before entering the programs. After capacity recovered the training probe completed 70 updates in 37.65 seconds inside training, 64.53 seconds through the final resource sample, with 8.00 seconds of cooling. Loss fell from 3.64444 to 0.79114 during this sample. These are practice measurements. No quality inference. Checkpoint at 60, SHA-256 `41263cfa29687cde9ebec57f365fd45c33a7a5d97df28978ab7aabe93caec5d6` under the private `v2incharacteralignedonceballadlarge1/pre` folder. The first continuation reproduced all ten verification steps, proof `72aa145cb1a3da8bb3c820a31aa8b7b3190deff946d3ffcdcacce089ef2f8fe3`. It reached the resource check immediately before update 177. Two consecutive samples there recorded 18,835 then 9,047 MiB free. The disk floor is 12,288 MiB. Peak temperature 79, last 78. The monitor's cached successful step was 164. Retain both the cached step and actual last sample. Discard no partial records. No final model from attempt one. Do not convert a loss reduction into a story result.

## Reproduction

From this directory define the local Python and private data root as in [the command guide](COMMANDS.md). Use verified upstream stages. Keep CUDA deterministic, one thread and an available power supply. A new session after a completed phase starts from its sealed artifact. An interrupted phase needs a fresh attempt number. For the example above the retained pre stage is sufficient, and the continuation command uses `fit 2`. For a complete **fresh** seed use the following pattern with the correct previously unused attempt numbers.

```powershell
& $py -I -B -u test_incharacter.py $h
$a='onceballadlarge'
$i=1
& $py -I -B -u incharacter_fit.py $h $a $i aligned pre 1
& $py -I -B -u incharacter_fit.py $h $a $i aligned fit 1
& $py -I -B -u incharacter_fit.py $h $a $i shuffled pre 1
& $py -I -B -u incharacter_fit.py $h $a $i shuffled fit 1
& $py -I -B -u incharacter_exam.py $h $a $i frozen smoke 1
foreach ($arm in 'frozen','aligned','shuffled') {
    & $py -I -B -u incharacter_exam.py $h $a $i $arm all 1
    & $py -I -B -u incharacter_exam.py $h $a $i $arm repeat 1
}
& $py -I -B incharacter_scores.py
& $py -I -B test_incharacter_public.py --public
```

Use `barebriefbase` and `bareequalres` for the small and GRU comparisons. The first frozen smoke is for the large first seed. The [portable timing work](seafold_trial.py) has distinct execution receipts. Count no extra confirmation seeds from repeating the same histories on another processor.

## Second local continuation

Seed 1 large, aligned. The retry from step 60 verified through 70 again. The last recorded training marker was 107. Before update 116 the monitor found 8,231 MiB free disk, 46 MiB free on the GPU and 76°C, after a maximum of 78°C. It stopped after 44.89 s. Preserve both attempts. The common restart does not create another independent seed. Use a new attempt number for another continuation, beginning with `fit 3` if no more attempts have started. See [SEAFOLD](SEAFOLD.md) for the separately verified route to a temporary accelerator.
