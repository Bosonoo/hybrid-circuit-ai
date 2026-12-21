# Did the user ask for that, or did the writer put it there?

[Protocol](LEDGER.md) · [Words and scoring](byline_cases.py) · [Replay](byline_run.py) · [Tests](test_byline.py) · [Motivation](NARRATOR.md)

Use the same frozen HINGE plain checkpoints for the small circuit, small residual GRU and one-read 52M for each of three seeds. The larger comparison changes training history and architecture. All conditions use textual observations, the deployed alphabet and the ordinary recurrent transition. The examiner supplies test histories. Neither the truth value of each reply nor a shortlist is given to the answering circuit.

First take twelve actual long requests on the HINGE transfer panel. Replay every symbol of the earlier draft through the same circuit. Require the first object answer to match, including stop or length limit. Replace the reply tape with the one for its partner or with a single end marker. The question and owner message stay fixed. Length and substance can both change. Only the original generation is evidence of autonomous drafting. No external document is available in this test.

Now hold length constant. Use six accounts with two requested items each. Two styles of requests differ independently of the two possible assistant notes. Each noun can occupy one leading-space piece. Five fixed positions can include the word once early, once late or five times. A neutral noun fills unused sites. From the same end state ask either about the owner's request or the assistant's own description. Require spontaneous replies ending correctly. Disagreements require opposite answers. Probe both questions again from an independent restored copy. One item pair follows the previously seen error. Report the five others separately. The synthetic payload receipt including the original vocabulary is `5d8b990d32fe3c007d8da45bc8c1cac0c5f81c2b3c06d6a9569901e34f211749`.

The one-read circuit's [mutable links](book_rivet.py) and [rolling entries](book_glint.py) accept owner text only. Assert both banks stay fixed through assistant output. This leaves all other activity free to change and the next question can still write. Exchange bank contents and ordinary activity independently with a different request that had **the identical note**. There is no model inference about whose experience to borrow. The examiner runs these changes to see where a source effect travels. No privileged intervention can pass the free writing or reasoning gate.

```powershell
& $py -B -m unittest test_byline
foreach ($i in 1..3) {
  foreach ($f in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u byline_run.py $h $f $i
  }
}
```
