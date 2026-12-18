# What displaced Rex?

This test speaks through the original character port of the same V2 circuit. It supplies each input symbol and takes the highest-scoring reply character until newline. It does not earn screen-reading or key-event credit. During measurement there is no answer teacher, history search, human correction or second answering network. A fixed 80-character limit bounds each independent reply. The old picture answers here are character sequences for pen steps. They are separate from actual simulated mouse drawing.

## A conflict with a picture

All 12 release answers were reproduced verbatim on COMPARE 1, 2 and 3. Correct answers were 12, 11, 12. Fit 2 said the dog was Alice after hearing Rex, a picture and a cup fact. Nothing in that conversation had renamed the dog.

| Exact name out of 14 familiar values | Fit 1 | Fit 2 | Fit 3 |
|---|---:|---:|---:|
| Immediately | 14 | 14 | 14 |
| Cup only | 14 | 14 | 14 |
| Picture only | 14 | 6 | 14 |
| Picture and cup in either order | 14 | 6 | 14 |
| Actual correction, immediately | 14 | 14 | 14 |
| Actual correction then both distractors | 14 | 6 | 14 |
| Alternate question wording after both | 14 | 6 | 14 |
| Erase links before question | 0 | 0 | 0 |
| Exchange late links, follow donor | 14 | 6 | 14 |
| Restore earlier voltages alone | 14 | 6 | 14 |
| Restore earlier link bank 0 | 14 | 14 | 14 |

All 14 unpractised three-letter names failed even on the immediate question, in every fit. All three recalled the picture and ball in all 14 familiar histories. Replaying one character at a time reproduced the bulk result. Freezing the links while asking also hurt some fits (0, 0 and 14 correct). The question itself uses memory.

## Testing which writes matter

The intervention tests share the exact same histories. Cutting a bank during the picture turn uses the known boundaries of that lesson. The deployed circuit does not get these labels. The passive instrument reproduced the original state exactly.

The update includes a previous-address write with fraction `a` and a reset with fraction `r`. The old content term is multiplied by `(1 − a)(1 − r)`. We squared the accumulated multiplier at each address and weighted by the initial across-name variation there. The fraction remaining on bank zero was 47.80%, 16.45% and 65.57% on the three fits. Reset alone left 100% in this test. It is possible to copy or recreate earlier information through the feedback loop. This measurement covers only its direct survival.

On fit 2, turning off resets kept six correct names. Turning off bank-zero writes recovered all fourteen, but the model failed to remember any of the pictures. No single bank cut got 13/14 names, pictures and ball answers on every fit. This rules out simply turning off those writes. It also separates this failure from the unsupported spellings.

## Reproduce from the saved V2 models

```powershell
foreach ($i in 1,2,3) {
    $model="v2compare$i/u001000.pt"
    & $py -I -B -u recall_test.py --checkpoint $model --name "v2recallcompare$i"
    & $py -I -B -u trace_write.py --checkpoint $model --recall "v2recallcompare$i" --name "v2tracewrite$i"
}
& $py -I -B recall_scores.py
& $py -I -B trace_scores.py
```

[Replies](metrics/recall_replies.csv) · [Counts](metrics/recall_panels.csv) · [Currents](metrics/trace_banks.csv) · [Cuts](metrics/trace_panels.csv)

## Training experiment

QUILL begins from the [combined checkpoint](DOCK.md). Only four native write offsets may change. All 6,144 mutable links, four layers and the rest of the single model remain in place. The write rule has no externally supplied lesson flag. The 60 practice batches have four independent speaker histories each. The learner sees gold characters during practice and learns from answer prediction errors, with triple weight on the name question. Names, questions, subjects, corrections, distractors and answer masking are in [quill_world.py](quill_world.py). Legal direct symbols come from the released vocabulary. Source, fitted weights and context of use are separate in the ledger.

```powershell
foreach ($i in 2,1,3) {
    & $py -I -B -u fit_quill.py --checkpoint "v2dock$i/u001000.pt" --name "v2quill$i"
    & $py -I -B -u quill_test.py --checkpoint "v2quill$i/u000060.pt" --name "v2quilltest$i"
}
& $py -I -B -u fit_quill.py --resume v2quill2/u000030.pt --name v2quillreplay2
```

The first and last prompts of an evaluated history have no teacher-supplied answers. The four-letter test uses eight new names relative to this practice set. The new subject and rendering of a picture in characters are an additional transfer check. The novel spellings were outside the old practice list. None of those qualifications permits a general claim of learning words from ordinary conversation.

### First measurement

Fit 2 finished all 60 updates (102,668 characters). Reloading at 30 produced identical parameters, decisions, loss, gradients and optimiser for the next ten steps. After the picture and cup, exact familiar names improved from 6/14 to 13/14, with the same result after correction. The remaining missing value was Ivy. Four-letter names on the dog and the held friend case improved from 2/8 to 6/8. The unrelated picture and ball answers were preserved on this test. The 14 unfamiliar names remained at zero.

The release fixture fell from 11/12 to 10/12. It now remembered Rex but twice failed on pen symbols. It still used the small square after saying it had changed the size, then added an extra step to a different path. This model fails the older-skill requirement. [Paired answers](metrics/quill_answers_2.csv) · [Retained skills](metrics/quill_fixtures.csv) · [Outcomes](metrics/quill_verdict.csv).

A diagnostic [subset replay](write_subset.py) freezes each of the 16 combinations of the four original and four fitted values across the entire conversation. Bit zero of the identifier swaps bank zero. It cannot earn credit by selecting a variant after seeing the answers.

```powershell
& $py -I -B -u write_subset.py --checkpoint v2quill2/u000060.pt --prior v2quilltest2 --name v2subset2
& $py -I -B quill_scores.py
```

### All three fits

The [direct scorecard](BY_CHECKPOINT.md) separates the old responses from each delayed answer. Fit 1 and fit 3 kept all twelve release replies, all 14 delayed familiar and corrected names, and eight of eight four-letter values on the friend test. As before, fit 1 missed all eight pen answers in that last condition. All six parent and fitted models missed all 14 novel spellings. In a new process restarted at update 30, fit 2 reproduced the remaining 30 updates through 60 exactly. This verifies a training restart, which differs from remembering a personal lesson through an application restart.

In fit 2 every one of the eight variants with the first bank changed lost the size and path responses. All eight with its old value kept them, but none exceeded 6/14 delayed familiar names. The first bank alone gives 11/14, with 12/14 corrected. The other three alone give 6 and 7. No subset solves the tradeoff. This supports a more selective write test.

```powershell
& $py -I -B -u fit_quill.py --resume v2quill2/u000030.pt --name v2quillreplay2
foreach ($s in 2,1,3) {
  & $py -I -B -u write_subset.py --checkpoint "v2quill$s/u000060.pt" --prior "v2quilltest$s" --name "v2subset$s"
}
& $py -I -B -u subset_scores.py
```

## Changing the existing character-sensitive write currents

The NIB comparison changes 260 entries of the existing 65 by 4 matrix instead of four bias values. Everything else in practice stays paired with QUILL. The native write signal has a chance to respond differently to different letters. Seeing the same letter in more than one role remains a problem.

On fit 2 the delayed familiar and corrected prompts improved from 6 to 13 of 14, again missing Ivy. Four-letter delayed answers went from 2 to 8 out of 8 after the picture and cup, both on dog and friend. QUILL gave 6 in each condition. The new five-letter test gave 2, 5 and 6 out of 10 for DOCK, QUILL and NIB and 2, 7 and 7 after correction. NIB retained the longer-name picture and cup replies, while QUILL damaged three previously correct drawing replies. None passed the 9/10 threshold. New three-letter names still scored zero out of 14.

The old fixture was still 10/12, below DOCK's 11. NIB solved the last pen answer but now also answered the resize command incorrectly. It drew a small square instead of the changed one. I expected less name recovery and more preservation. Improving the answer for one class and moving the damage to a different command is a failure. An independent loading of NIB 2 at 30 reproduced all 30 subsequent updates exactly.

[All character-conditioned write fits](metrics/nib_fits.csv) · [Direct answers](metrics/nib_panels.csv) · [Original replies](metrics/nib_fixtures.csv) · [Longer names](metrics/five_verdict.csv) · [Subset records](metrics/subset_choices.csv)

```powershell
foreach ($s in 2,1,3) {
    & $py -I -B -u fit_quill.py --target nib --checkpoint "v2dock$s/u001000.pt" --name "v2nib$s"
    & $py -I -B -u quill_test.py --checkpoint "v2nib$s/u000060.pt" --name "v2nibtest$s"
    & $py -I -B -u five_test.py --dock "v2dock$s/u001000.pt" --quill "v2quill$s/u000060.pt" --nib "v2nib$s/u000060.pt" --name "v2five$s"
}
& $py -I -B -u fit_quill.py --resume v2nib2/u000030.pt --name v2nibreplay2
& $py -I -B quill_scores.py
& $py -I -B five_scores.py
```

## Did the revised writes preserve all earlier skills?

No. On fits 1, 2 and 3 the familiar delayed scores went from 14, 6, 14 to 14, 13, 14 of 14. On the 12 original questions NIB retained 12, 10, 12 compared with 12, 11, 12. Fit 2 lost two previously correct answers even though the net change was only one. Fit 1 lost one of eight four-letter delayed answers. The transfer drawing failed on all eight histories for fit 1 on the parent and both changes. The corresponding other fits kept the eight drawings. On ten five-letter names NIB gave 10, 6, 10 before correction and 10, 7, 10 after. Both other fits were already at ceiling on those five-letter questions. All three fits still failed all 14 unfamiliar three-letter recalls. The narrower write adjustment changed interference in a way that depends on the base fit. Neither revision solves spelling a name the model has never practised.
