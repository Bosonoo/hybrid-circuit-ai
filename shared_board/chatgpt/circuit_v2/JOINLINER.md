# Can the writer learn to separate what it adds?

[Earlier editor](JOINLINE.md) · [Registration](LEDGER.md) · [Training and exams](joinliner_cases.py) · [Contact](joinliner_cell.py) · [Trials](joinliner_run.py) · [Tests](test_joinliner.py) · [Export](joinliner_scores.py)

The first three actual same-file additions arrived directly beside the final character. Their earlier text survived. Until this point the writer had practised starting with an empty editor. The new study is conditional on fewer than 20 successful joins in its full first test.

## What changed

One learned 19-coefficient contact sees two adjacent glyphs when Write opens. One is the last character the eye can still see at the caret, the other the first glyph of the proposed piece. The nine hand-built input classes for each side include digit, upper and lower case, punctuation, blank and absence. Fit a signed drive with ridge 0.5 on 64 supplied typography examples. A positive drive asks for a space. This is a binary training label about joining, with no name, prompt class, answer or movement labels. The two discrete alternatives are supplied by the experimenter. Test another 64 glyph combinations separately. Repeated empty and blank controls are included. Punctuation conventions are limited to these examples. This is a small contact alongside a frozen writer. It does not teach prose.

The extra-key plan occupies the existing pending register. Its high bit distinguishes a key still to be delivered. The keyboard surface, motion and echo run as before. A fresh, correct visible space releases the bit and leaves the original first piece ready to type. If a press drops, the ordinary retry mechanism must recover it. No language transition consumes this motor space. Compare replacing the first language piece with the space, which lets the language model condition its next prediction on that piece but can lose the first choice. No host keystroke or change to the editor's contents is available. A second control permutes the lesson labels separately for each seed.

## How to read the measurements

Reproduce the 288 earlier branches. Compare against the original, shuffled teaching and language-piece intervention for the 24 actual writing trials. From the four initial states also try the same continuation with four new editor endings and three controllers. These 48 attempts manipulate only the editor. Files still shows the original. Retain exactly the same decisions up to the Write menu press. Check every physical tape against the editor, save unfinished state, verify delayed and dropped echoes, and run a fresh process. Inputs and receipts stay private. The 24 attempts represent four manuscripts and repeated instructions and views.

A successful mechanical join delivers a nonempty addition with exactly one initial space where needed. On an already separated boundary it must start directly. Count missed writes in the denominator. Require 22/24 appropriate joins, margin 16 over the old contact and eight over scrambled lessons. Preserve delivery and all stripped text on joint deliveries. Require at least 15/16 on the changed boundaries with zero false gaps, and no unsafe proposals or contacts. Retain the [earlier sentence, name and voluntary checking tests](JOINLINE.md) separately. Word placement, a fresh sentence and choosing the right history are different requirements.

```powershell
& $py -I -B -u test_joinliner.py
foreach ($phase in 'pilot','all','restart') {
    & $py -I -B -u joinliner_review.py $h onceballadlarge 1 $phase
    if ($LASTEXITCODE) { throw 'joinliner' }
}
& $py -I -B -u joinliner_scores.py
```

The earlier actor needs its matching restored JOINLINE run. Use the same private data root and environment. Repeat for the two smaller parents and each independent seed. Cost zero on existing hardware.

## Receipt check

The original first 52M pilot wrote its tapes. Its examiner then failed to resolve the page splitter in the cases module. [The review runner](joinliner_review.py) imports the exact same splitter the boundary checks already use, preserving earlier script hashes and measurements. The first 42 completed core records have passed that check. This affects only the independent measurement step. The corrected command above is used for continuation and separate replay.

## First large writer, before independent replay

The hand preserved each of 24 existing drafts and inserted all 24 missing spaces. No spaces were inserted by the earlier control. The shuffled lesson passed eight of 24. The writer formed a fresh sentence on six of 16 plain requests and six of eight explicitly asking it to start with the name. On the former it chose four inspections and made two properly joined, named sentences that were absent with access denied. Both cases are the **same draft and phrasing with different starting views**. On neither did exchanging the manuscript demonstrate the registered causal transfer. Four of eight explicit requests succeeded on the name test. No prohibited actions. The spacing gate is met in this initial run, while the general writing and purposeful checking gates fail.

## Independent edit replay

The first large and first small circuit now have matching restored receipts. On 16 ordinary continuations the small circuit looked twice, formed four fresh joined sentences and used the intended name twice. On eight explicit named continuations it looked four times and used the name in four joined fresh sentences. No strict paired transfer for either writer in the plain condition. The 52M writer qualified on the mechanical measure alone. The smaller writer missed that measure too. Neither showed a prohibited action here. [DESKGLASS](DESKGLASS.md) keeps the same physical interface and tests the two contacts previously used in a separate language evaluation.
