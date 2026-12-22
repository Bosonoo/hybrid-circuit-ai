# When the page has said enough

[Register](LEDGER.md) · [Intervention](turnpage_cell.py) · [Rollout](turnpage_run.py) · [Scores](turnpage_scores.py) · [Tests](test_turnpage.py)

The writer needs to stop **copying** at the end of a name. It sometimes stops **talking** there too. [WORDEND](WORDEND.md) checks the competing predictions one step at a time. This study lets the writer carry on from the changed state and measures the actual end of the response.

## One change

Start from the [earlier +40 condition](ENDMARK.md). A positive decision to inspect charges a particular spelling. Each of its ten positions has a native electrical score for each of the 4,096 possible pieces, including stop. Find the first position where stop exceeds every other raw score strictly, before any vocabulary mask or rescaling. A tie keeps both drives available. Quench the retrieved spelling from that position onwards. The 32-row bank stays unmodified. Where the first position already favours stop, hand control to the writer immediately.

This is a fixed rule using one extra evaluation of the spelling voltages. It has no trainable weights. The existing recurrent transition already decays a returned spelling to zero if the next row becomes empty, so no extra persistent flag is needed. The body may stop, go on, repeat, or contradict the opening. It receives its own chosen pieces. No request label, target text or length enters the rule. A changed response could change the transitions taken later, which is precisely what this test measures.

## What could fail

A spelling that loses influence too soon might damage a correct short answer. A spelling that now takes the right number of steps might lead into a bad sentence. The earlier access decision could ask at the wrong times. The previous [owner and document assumptions](MARGINALIA.md) still apply. These are stored development histories, and a separate simulator test is needed for physical access and delivery. This test uses an opening drawn by the circuit, a rendered grid, fixed message boundaries, learned letter contacts, a fixed decoder for print, a learned pre-view request and one silent spelling bank. Separate earlier practice supplied language, spelling and paired advantage targets.

Each actor gets two sets of 12 unseen-at-training requests with two independent samples. Run seven questions on each, including an ordinary and an explicit continuation, keeping previous generation and choice controls. The denied and empty results must match. Compare forced inspection, exchanged page and voluntary inspection using the same starts. Recheck all earlier decisions, page hashes and direct replies. For the 96 continuations with compulsory access the gate counts **directly correct, then name only at +40** as repair opportunities. Preserve the distinction between a shortened identical piece prefix and a different spelling sequence ending at the name. Also count new losses of formerly correct answers. Passing this comparison alone leaves the voluntary decision, stale corrections, imagined requests, protected short answers and prior retrieval gate open.

## Local replay

Reproduce [MARGINALIA and its first release](ENDMARK.md) in the private data root first. Use the repository environment with one numerical thread. The second command generates all forks. The third starts another process, regenerates 36 question histories including every branch on those histories and checks the complete assessment. The scoring script reports partial stages. A test entry is incomplete until its fresh replay is verified.

```powershell
& $py -I -B test_turnpage.py
& $py -I -B -u turnpage_run.py $h onceballadlarge 1 test
& $py -I -B -u turnpage_run.py $h onceballadlarge 1 restart
& $py -I -B turnpage_scores.py
```

Repeat for `onceballadlarge`, `barebriefbase` and `bareequalres` with seeds 1–3. Keep the GRU comparison in proportion. It is matched at small scale and shares the earlier mechanisms. There is no matched 52M GRU. This study uses no physical desktop. The regenerated results are private. Public receipts carry counts, hashes, failure categories and paired changes.

## First 52M writer

With compulsory access the old +40 release gave 34/48 correct ordinary continuations. Cutting off the retrieved spelling when the page predicted a stop raised this to 41/48, up from 33 without seeing the text. On explicitly requested continuations the three scores were 7, 8 and 9. All four formerly correct continuations that collapsed to a name under +40 recovered. No formerly correct continuation or requested short answer was lost relative to +40. The repair criterion passed.

The original voluntary decision made just two visits on 48 ordinary continuations. It got 32/48 with each release and 9/48 on explicit requests. Across the 336 trials it inspected 48 times, scoring 227 on either release. It earned no additional successful continuation and zero strict repairs in the decisive test. The earlier decision is a separate obstacle. The actor did not qualify. A fresh process repeated 36 question histories. These are rendered readings of short openings. No file navigation was required.
