# Can the free writer use a page when continuing its own text?

[REOPEN](REOPEN.md) recreated 65 submitted stories and found 54 suitable for changing a visible name. No writer got both file answers right on a matched paper pair. No writer produced two qualified next sentences for the pair. The proof of a character reaching the optical surface ends before the separate owner-only spelling bank. Giving the page the authority of a new owner command would also let a revision to the story change the original instruction.

## Single change to the actor

Keep the existing protection. Add one 32 × 192 conductance field to the writing state. It receives the initial instruction and the rendering of the first 288 characters when the examiner reopens it. It receives the user's question next. It holds on the writer's own outgoing pulses. There is no new persistent transcript. The deposited values are word spellings with up to 12 positions of 16 signed contacts. Each word sees frozen embedding features from the first and last pieces, four formatting flags and a page or owner contact. Four local exchanges predict per-row deposits and holds. The same circuit selects a mixture of rows. Training teaches when to use the mixture and whether the stop belongs to the answer. A stop can release the writer to the existing language output so that it must finish a sentence without a supplied prefix.

The field has a hard aperture. It cannot affect speech until a document is seen. The gate also opens by exactly zero at initialisation. For position j the mixing weight is the positive part of twice the learned use probability minus one, times the probability of no earlier spelling stop, times one minus the current probability of a spelling stop that should release the narrator. The word pathway competes in the original 4,096-way vocabulary. The decoder uses the parent's ordinary device mask, sampler, temperature 0.60 and saved random stream. There is no copy string in the simulator. The ordinary output may ignore the spelling or undo it. The hand and the selection of Files are outside this directed test. No application sees an event.

## Supervision and comparison

The two lessons have the same 1,536 target histories in the same order. The control swaps entire training pages in predetermined neighbouring pairs. The oral request, target spelling including stop, desired use and desired finish stay fixed. The auxiliary use and finish labels, word detector, source signal, extra currents, optical font, examiner selection and 12-position release mechanism are explicit aids. Requests, pages and questions are synthetic. Blank pages in practice receive no file target. They can still be followed by a question about the original owner. Train only the field for 16 passes in groups of 24 with AdamW, rate 0.003, betas 0.9 and 0.98, weight decay 0.002 and global clipping at one. Replay updates 101–110 from update 100 and check every saved coefficient digest. Check the first-step gradients. See [case generation](leafmark_cases.py), [new currents](leafmark_cell.py), [training](leafmark_fit.py), [free rollout](leafmark_run.py) and [grader](leafmark_scores.py).

Each arm recreates the same earlier story and its final state by regenerating the complete original output once per parent, including the stop. Both versions start from that same state and their own initial request deposit. Require the earlier character string, draw count, view fingerprints and all three absent-view outcomes. Keep failed editors. For the main cases use the exact wording, limits and grading from REOPEN. The 12 additional paired names and questions are separate synthetic controls. They test transfer to fresh spellings and sources without making the actor generate a new draft for those controls. Their original and altered pages are both rendered and read. An unrelated response must match what the unmodified speaker produced on both views, including the first contact, stop, blocked contacts and number of draws. Blank-page behaviour is scored separately. The unrelated question checks interference only, not the correctness of the old answer.

A qualifying fit must cover at least three of the four real cases and complete at least three. Completion needs both exact source answers for both names and two terminated, nonrepeated sentences with the right names and no rival. Require a gain in real continuations without any losses relative to no view. It must beat exchanged practice by two real paired file answers and deliver at least 9/12 fresh source pairs, 6/12 paired continuations and 11/12 unchanged unrelated responses. A sentence passing these checks may still be poor writing.

## Local replay

Use the same private parent roots and completed REOPEN visits. The first test uses `balladlarge 1 orchard`. Repeat for `briefbase` and the smaller GRU `equalres`, both `orchard` and `spindle`, seeds 1–3. The GRU has no large matched counterpart.

```powershell
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_leafmark'])"
& $py -I -B -u leafmark_fit.py $h balladlarge 1 orchard
& $py -I -B -u leafmark_run.py $h balladlarge 1 orchard
& $py -I -B -u leafmark_scores.py
```

Models, generated prose, draft paper and private validation receipts remain under the local data root. This study has no evidence of a new spontaneous choice to reopen a document. See [SELFREAD](SELFREAD.md) and [SELFREADR](SELFREADR.md) for the separate motor question.

## First large ORCHARD checkpoint

Four of four old drafts were eligible. With the learned contacts, both questions about the original instruction were right on four pairs and both about the file on two, versus four and zero with shuffled teaching. Only one pair began both continuations with the right name. None met both sentence tests. In one changed continuation the character from the earlier page reappeared after the new name. Giving a name a strong start does not ensure that the subsequent language follows it.

All twelve new cases were eligible. Both starts were right on seven and both file answers on two. Neither separate source use nor successful continuation nor preservation of unrelated replies scored a single complete pair. The prediction of more than six new pairs with both sources right was wrong. The two-file advantage on the old drafts met the comparison threshold on this fit. No end-to-end pass. The examiner opened the page. Nothing here measures the decision to look back.

## Other two ORCHARD models in seed 1

Of four real drafts, two small-circuit and three GRU pairs qualified. The small circuit got both original and printed sources right on two and the GRU on one. No paired continuation. On the twelve new examples each smaller model separated both sources in all twelve. Neither did so on any with exchanged practice. Only the smaller circuit preserved unrelated output in all twelve pairs, with zero for the GRU. None of the three models gave a successful continuation on both versions of any of the twelve. These differences motivated [BOOKLIGHT](BOOKLIGHT.md). The [FIRSTSTOP](FIRSTSTOP.md) analysis separates later failures from failure to write the first words.
