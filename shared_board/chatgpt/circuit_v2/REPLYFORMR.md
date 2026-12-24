# REPLYFORMR • Learn to continue when the same name opens a full story

Registered 2026-12-24 00:46:45 UTC after [REPLYFORM](REPLYFORM.md) failed all three triple tests with 49 / 35 / 30 of 256. The first linked writer closed 48/48 return stories early, mostly ending within the opening sentence. Keep all its failures and earlier controls. One declared revision, changing only the practice curriculum. No new writer weights, architecture, state dimension, thresholds, loss, token rules, input masks or runtime choices.

## Compare alternative teaching

Cross varied wording with selecting difficult **continue** examples. Fit both, wording alone and difficult prefixes alone. Keep the first course as the fourth reference. Repeat the GRU gate and shuffled cue control on both changes. Same seeds 1, 2 and 3, original openings, one negative per group in addition to the paired stops and earlier prefixes, first-release learning rate and exposure. No new rental or external material. No use of any scored draft for training.

* Vary how the owner asks for a name, an occupation with a name or a sentence. Include distractor words. Retain the intended answers. Leave all held prompts out, including the exact name and writing requests on the repeated WRITELINK evaluation. Include some examples with a question about a different person, with no directions in the input beyond the post.
* Long replies were represented by only one uniform chance of continuing in an occasional training story. Sample that control from equally sized groups of natural continuations near word and sentence boundaries and later in the text. Use practice-only ownership situations and story orders. Include starts with and without accounts and conversation. Keep one control opportunity per lesson. Report flat exposure and any difference in number of piece comparisons.
* Original 256 common openings with three alternate turns and changed names per seed. Same unaltered linked and twice writers from WRITELINK on all 144 story enquiries per parent, plus earlier calls and skills. Use the original acceptance marks. Require a clean comparison against the actual earlier baseline on identical draft sources. No downstream credit for a fork if a preceding response changed. The proposed stopping signal never sees a timer target or a correct name. A decision to end is final.
* Additional diagnostic on 256 new openings and requests with unseen names. Use four requests on the **same** offered text. Name, name and trade, a full sentence, or a whole story with no early stop. Require 75% complete quadruples for further integration, no more than five shortened whole stories. No post-selection of a wording family, no new run if it misses. This still only tests answer length. The text itself is supplied on this extra diagnostic.

I expect hard continuation practice to reduce the worst panel of early story cuts from 47 or 48 to fewer than twelve on both first writers, yet to miss the allowance of one. I predict higher three-way transfer with varied wording in at least two seeds. Increased reluctance to decide might shorten fewer stories while losing useful name answers. I would decline incorporation if a first-word cutoff, silence or loss of old conversation explains a gain.

## All 15 revised fits and the first paired writer replay

Tested with the earlier openings. Initial three-way accuracy 49 / 35 / 30 per 256. Wording alone 108 / 110 / 85, hard continuations alone 74 / 81 / 59 and the two together 68 / 70 / 44. GRU with both 64 / 72 / 26. Shuffled requests zero triples on each seed. The wording-only advantage over the original occurred in all three. On the new four-way openings, all three combined fits cut all 256 supplied long continuations early, as did all three GRUs. Zero complete sets.

On the two actual first-seed writers (linked and twice) with the same survey of 48 return histories, the revised brake turned 0 / 0 exact name answers into 36 / 37 in frozen replay. A first-word rule also reached 36 / 37. With both training changes we would still shorten 32 / 32 original stories. Only 15 / 15 histories support credit for an unchanged draft and a correct name at the end, compared with 20 / 18 in the matched GRU gate. My prediction of fewer than 12 early endings was wrong. Zero promotion. The study has no access to a changed future under any early termination. The full replay and the unchanged prefix are both necessary to quantify this failure.

## Commands

Using the [earlier CPU environment](REPLYFORM.md) and original fits for each seed, rerun in order. The two frozen writers require their own earlier exams to be verified. The common memory and answer controls are retained. Each fit rechecks exposure, order and the original initialisation. Each exam rechecks every earlier writer proposal and baseline stop.

```sh
for i in 1 2 3
do
  for mode in fit repeat
  do
    "$CPU" -I -B replyformr_fit.py "$H" "$i" "$mode" || exit 1
  done
  for writer in linked twice
  do
    for mode in exam replay
    do
      "$CPU" -I -B replyformr_run.py "$H" "$i" "$writer" "$mode" || exit 1
    done
  done
done
"$CPU" -I -B replyformr_scores.py
"$CPU" -I -B test_replyformr_public.py --public
```
