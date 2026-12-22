# Which word did the hand try to type?

The hand opened the right page [in PAGEFLIP](PAGEFLIP.md) and often failed anyway. A direct test of the original spellings points to selection *within* that page. This is a frozen diagnosis. A subsequent training test is [PAGEFLIPR](PAGEFLIPR.md).

[The examiner](typefocus_exam.py) reproduces menu travel from real saved simulator states and verifies the motion tape, draft, scene receipts, question vote and state before any interventions. The hand and language circuit run together. The examiner compares spelling currents to the signed piece sequences already present in 32 rows. Rows 0–15 contain the owner's side and 16–31 the visited page. The code checks the owner rows did not change and compares the actual charge when active. It freezes a copy while asking what would happen if only one side, a different question or just the first row on the desired side were allowed to contribute. That last intervention **supplies a position**. It earns no reading credit. On an inactive branch a readout can still be probed. A successful probe alone does not type anything.

## First two restored fits

Six sets of eight trials reuse four drafts. Columns give the available spelling, the original answer as delivered, then three examiner probes. The probe score for each displayed count agrees with the comparison on exact letter pieces with a stop for the raw branch. See [code for the intervention](typefocus_exam.py) and [the full measurements](typefocus_scores.py), including the wrong-side control and missing targets.

|Writer and question|In right half|Delivered|Raw|Right half alone|First row alone|
|---|---:|---:|---:|---:|---:|
|52M opening word|8|0|0|0|8|
|52M last view's first word|8|0|0|0|8|
|Small opening word|8|6|6|6|8|
|Small last view's first word|8|0|0|0|8|
|52M name|6|6|6|6|6|
|Small name|6|6|6|6|6|
|52M job stated by writer|5|1|2|1|0|
|Small job stated by writer|6|0|0|0|0|

Both the earlier owner job questions and the new owner job questions were 8/8 on both agents. Both had just six valid writer-job targets of eight. On the 52M draft-job test one of five valid misses lacked the targeted spelling on the page side. On the small model all six misses had it. Four of eight spelling routes were active in each draft-job set. A familiar name cue got six of the 52M opening words, zero for the last view. It could be answering a name question. On all 16 word trials the unchanged spelling read matched what each agent delivered. The source clamp gave no net gain, missing the eight-repair criterion. The stronger positional ceiling and poor raw 52M results were predicted. The data justify studying how the question addresses a particular row.

## Reproduction

From this directory with private PAGEFLIP and joint PROTAGONIST replays present, substitute each writer and seed. The first run under [the old reader](typefocus_run.py) stopped when it treated pending logits as bank state. The corrected examiner identifies the additional pending output and checks it before reading. Keep that earlier failure. The initial registration used the already assigned label TYPECASE, corrected to TYPEFOCUS before creating the files.

```powershell
& $py -I -B test_typefocus.py
& $py -I -B typefocus_exam.py $h onceballadlarge 1
& $py -I -B typefocus_exam.py $h onceballadlarge 1 --restart
& $py -I -B typefocus_scores.py
```

No human screen, desktop actuators, external answers or rental. The probe changes are examiner-only and confined to synthetic histories. A restored fit verifies determinism and adds no new samples.
