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

## First seed across bodies

At the same question after an empty reply, the writer's own actual story and a story swapped across two requests respectively, exact recall of the item was 12/9/2 for the 52M circuit, 10/3/3 for the smaller circuit and 5/3/4 for its GRU comparison. All are out of twelve repeated requests. Swapping the actual story changed ten, ten and eight answers. The 52M writer's two owner-only memory pathways stayed unchanged through replay of the draft. That does not keep the eventual answer fixed. Other activity continues and the question itself can write.

In the separate controlled note, increasing a conflicting mention from one early occurrence to five reduced correct answers about the original request from 10 to 4 and from 12 to 7 for the 52M body on the two styles. Correctly answering both source questions with five mentions happened 0 and 1 times. In this study the examiner replays text through the internal writing channel. It never tests voluntary document selection. See [the independent physical check](LOOKBACK.md).

## All three fits per family

[Decisions](metrics/byline_decisions.csv) give the following counts out of twelve per seed. Columns list seeds 1, 2 and 3 in that order. Changes and repairs compare the matched reply after the real story with the one after replaying the other story.

| Writer | Empty reply | Own draft | Other draft | Changed answer | Repaired / lost |
|---|---|---|---|---|---|
| 52M | 12, 12, 12 | 9, 10, 9 | 2, 5, 6 | 10, 7, 7 | 0/7, 0/5, 1/4 |
| Small | 10, 11, 9 | 3, 7, 5 | 3, 7, 4 | 10, 8, 10 | 2/2, 3/3, 2/3 |
| GRU | 5, 2, 6 | 3, 2, 2 | 4, 0, 3 | 8, 10, 8 | 1/0, 0/2, 1/0 |

The content can perturb a response substantially even when the number of correct responses barely changes. No fit cleared the complete source groups. Querying the writer's own output can displace a detail from the request.
