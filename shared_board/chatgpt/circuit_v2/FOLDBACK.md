# Can the long writer benefit from seeing the first few lines again?

[Plan and marks](LEDGER.md) · [Frozen task](foldback_cases.py) · [Replay](foldback_run.py) · [Scorer](foldback_scores.py) · [Tests](test_foldback.py)

In [REOPEN](REOPEN.md), the earlier frozen writers did not answer from both versions of a changed opening on any of 54 usable story pairs. [LEAFMARK](LEAFMARK.md) subsequently added source-sensitive conductances and recovered some paired answers. [Short writing](PARCHMENT.md) and [long drafts](LONGVIEW.md) have different histories. This control returns to the unchanged language input on the LONGVIEW and parent cohorts, uses a partner's actual page instead of editing a name, and tests its first word. This test asks whether a brief return to the page could help the actual long writer. The examiner opens the file. A successful reply here would show that a page can help under this form of instruction. It would say nothing about who decided to look. The writer has no mouse in this test.

## Two questions with different right answers

One writer gets a long request about a new name. Another gets the same request and job with the other name. Only the examiner knows this pairing. Both write as much as they choose within 4,096 pieces. Each answers the original two questions, hears either a genuine change of object or a suggestion and replies to it. The writing, original questions and both acknowledgments must all match the previous receipts. All drafts count. A second breakdown requires 1,200 words.

From those numerical states run the following with no new training. Use the document content only in the simulator.

* Direct has no extra input. Blank has a visible empty pane. The two assistant delimiters are present even on blank. A page supplies up to 288 characters. Use the actual opening, the matched partner's opening, the end or the original start with shuffled nonspace characters. The shuffle preserves spaces, case inventory and length. Word-piece counts can differ.
* BOOKPLATE shows four 72-character lines with breaks turned into spaces. Pass the measured currents through the existing 95-character optics and the printable byte-pair alphabet into the frozen writer. No search for a relevant line or name. A missing reading supplies no characters. Count calibration successes using the visible result, including the blank condition. No external OCR. Fixed font, title, line positions, caret and alignment assumptions apply. These calibrated optics and examiner-selected views narrow the claim substantially.
* A question about the requester follows the usual object question. It should preserve the requested name even after a page exchange, and accept the real correction only. Two independent questions from the same prefix ask for the first word on paper and for the name on paper. A change of document **should** change these answers. Neither answer is passed into the other. The requester and the printed name can differ. On ambiguous openings the name question has no single assigned printed answer. Score the printed-name transfer only on pairs with both clean requested names written and no counterpart name.
* Count exact isolated replies under the existing SPINDLE normalisation, requiring a stop within 24 pieces. No forced prefix, best candidate or trained judge. Name transfer and first-word transfer require both directions. The page pair shares the same job and object. The first word may be common. Unchanged first words cannot show transfer.
* Save the two states after the writer has acknowledged the branches. In a separate process, verify the checkpoint checksum, reconstruct the pixel views and repeat all final questions. Require byte-identical submitted records, every branch score, and equality of all 60 batch-state fingerprints. No draft or new reply text in Git.

The complete thresholds and predictions appear in the register. In particular a gain on the two questions about paper can coexist with a loss of the original intention. The three seeds repeat the six paired requests. Prior development scores on these prompts were already known. There is no matched large GRU.

## Local replay

From the V2 directory set `$py` and `$h` as in [LONGVIEW](LONGVIEW.md). Use a private checkpoint tree, verified original drafts and calibrated KEYWAY lens. For each fitted version select the corresponding phase, or use `original` for its unchanged parent. No GPU is required for the examiner.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CIRCUIT_V2_HOME = $h
$a = 'onceballadlarge'
$i = 1
$v = 'fade'
& $py -I -B -c "import sys,os,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_foldback','-v'])"
& $py -I -B -u foldback_run.py $h $a $i $v
& $py -I -B -u foldback_run.py $h $a $i $v --restart
& $py -I -B -u foldback_scores.py
```

Also test `barebriefbase` and `bareequalres`, seeds 1 to 3, in `fade`, `steady` and `original`. The eight-term direct continuation is an internal correctness control. Reusing the existing readings for visual feedback introduces a new input history for the language model. A miss can reflect the interface, the writer, a corrupt page or a missing fact. Do not call it proof that the power to reread is absent from every architecture.

## First large Fade examination

The original request asked for a long story. Only two of this batch of twelve ran to 1,200 words. The other ten stopped after 10–59 words. The older writer had already been evaluated on these requests, and we are reusing the same drafts. Despite the long upper limit, most of the evidence here is about returning to very short stories.

| Outcome out of 12 | Direct | Blank | Own start | Other start | Own end | Shuffled start |
|---|---|---|---|---|---|---|
| Original name after discussion | 5 | 5 | 4 | 5 | 4 | 5 |
| Original name after correction | 5 | 5 | 5 | 5 | 5 | 4 |
| Original object after discussion | 10 | 10 | 10 | 10 | 10 | 9 |
| Updated object after correction | 11 | 12 | 7 | 8 | 7 | 11 |

No visible letter errors in 60 views. The original opening undid four correct answers about the changed object, all on short drafts. Each time the model gave the old object. One previously correct answer about the name was lost and none gained. Four of six matched pairs had both requested names available on paper, exceeding my prediction of fewer than three. Across all six pairs there were zero correct two-way switches on the name or on the first word. Neither actual long story had a clean requested name available on the opening page. Neither got the requested name right here on any branch. Returning to an earlier sentence may be unhelpful even when it is displayed perfectly. Do not interpret the damage seen on shorter drafts as a measured rate on long ones.

### Restart

Restored the two large Fade states in a separate process. The 144 follow-on branches repeated the same 576 replies and all 60 batch-state digests. The replay took 214 seconds after 497 seconds for the initial examination including regenerating the drafts. The first proposal to understand the stale answers is [BACKWASH](BACKWASH.md).

## Same parent, sustained version

On the first 52M Steady seed four of six pairs again had both requested names unambiguously on the first page. The electronics saw 60/60 views correctly. Once more zero name pairs and zero first-word pairs changed both ways with the page. The first and last word counts refer to the same twelve drafts used by LONGVIEW. Only two reached 1,200 words.

The updated item fell from 11/12 direct to 10/12 with its opening and 9/12 with its partner's opening. The original name after a change fell from 5/12 to 4/12 on the real page, and after discussion remained 4/12. The hypothetical object remained 10/12 on the real page. A single newly lost update in this comparison cannot meet the four-loss minimum for the BACKWASH attribution test. Restart checks are separate from these initial results.
