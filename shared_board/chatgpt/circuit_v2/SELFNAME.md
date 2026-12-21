# Can it get back to a character it invented?

[Protocol and predictions](LEDGER.md) · [Cases](selfname_cases.py) · [Frozen actor](selfname_run.py) · [Batch adapter](selfname_finish.py) · [Parent](TURNBACK.md) · [Simulated desk](FIELDNOTE.md)

We gave the writer an occupation and an object. The character's name was up to it. Two repeated samples started from the same words. A changed name in the second draft allowed a stronger test. If we showed the second document to the writer of the first, did it change its answer? Could it still distinguish what it had originally written from the name currently on display?

## Boundaries

* Use the final LONGVIEW Fade circuit after 4,096 updates, with the Mixed INSETR page and the ordered POLARITY request current. No further weight changes. Test the 52M circuit and the approximately 5M circuit and residual GRU separately on seeds 1, 2 and 3. No equal-size GRU for the large circuit. Keep direct text and role markers for the conversation, a calibrated glyph sensor for the page and a simulated file made from the actor's own output. No key presses or application control are measured.
* For each panel, twelve independent requests run together. Each has two openings at temperature 0.8. The generator gets 12 token positions for a name or 64 for a sentence. It feeds its own pieces back. It gets no suggested opening name. An interruption and a real change each branch from the state immediately following the opening. Never add an end signal for a missing stop. The score includes every attempt.
* Interrogate three saved states, with ordinary and interrupted recall worded identically. Also ask what is printed, ask the originally requested object, ask for a further sentence and ask for the corrected character. Greedy answers have 12 positions including stop, or 64 for the continuation. The four worlds start at the same state. Run once without the page path, then allow original, exchanged and blank light independently. An examiner gets the raw text for scoring. The page path can see up to 288 printable characters from the beginning in the calibrated layout, with line breaks turned to spaces. There is no externally supplied name to copy.
* The current that admits light only takes the question. It is computed **before** seeing the page. In this version two identical requests therefore cannot trigger different checks as a function of memory strength. Test that invariant on every branch. With the gate closed the answer and returned body must equal the direct run. With it open, the actors still have to turn the view into an answer. The examiner places the page within reach. There is no search for files.
* Use an ended capitalised word excluding common starts and request words. The name panel requires exactly that word. The other panel requires one complete sentence with at least four words and a relevant job or item. This catches some formatting errors, permits some unlikely names and rejects a bare name followed by a full stop. A correct continuation must start with the same name, have a relevant detail, stop properly and omit the rival name. This is a surface check. Read the prose separately for coherence. Report both directions of each pair together. The stricter page test also rules out producing the original name from a blank. There are twelve questions of origin per panel, not 24 unrelated prompts.
* Thresholds and sample draws are in [the frozen cases](selfname_cases.py) and the log. Require at least eight distinct valid pairs, six following printed swaps in both directions, four recalling their own name even after a swap, four pairs of correct continuations, at most one spoiled answer per task and at least 18 genuine changes accepted per panel. The extra test requires four repairs after distraction and greater use for mistakes at identical wording, with a genuine difference in look rates. That is an intentionally difficult negative control under this question-only gate. No change in confidence follows from mere use of a page.

## Reproduce

The first run stopped before measurement because the inherited caller expects one shared question instead of a list of twelve identical strings. Preserve its settings. The adapter verifies the list is constant and passes the shared string to the same caller. No case, response, threshold or fitted coefficient changed.

```powershell
python -I -B test_selfname.py
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        python -I -B selfname_finish.py $h $a $i
        python -I -B selfname_finish.py $h $a $i --restart
    }
}
python -I -B selfname_scores.py
```

Use the same local private data root as the parent. Run each arm once its matching INSETR and POLARITY parents are ready. The restart reruns both samples from scratch including interruption, change and sensor, then tests four preselected batches of twelve follow-ups. [Public reporting](selfname_scores.py) verifies input hashes, the scored records and original text hashes. The texts, rendered views and weights stay private. Tables cover completed stages only. Each decision is conditional on all stages present for that actor.

## First 52M sample

For the standalone request 2/24 outputs passed the strict name test and 0/12 prompts yielded two valid different names. I predicted at least four valid names and was wrong. Three further replies gave a name with a full stop. The sentence task had 3/24 valid openings, with two different names for 1/12 prompts. In that one pair the next sentence followed the page both ways. Neither direction of the direct continuation used the character's name. The printed question also followed both exchanges, but one direction gave the right name even from a blank. This leaves zero pairs on the stricter printed score. The actor answered the ordinary recall question correctly for one of two usable name-only outputs and zero of three sentence outputs, with the same totals after interruption. On both panels it read all 24 pages when asked about the printed name or told to continue, and none when asked which name it chose. It answered 22/24 real changes on each panel. Neither panel passes. The forecast of few distinct pairs and no targeted checking held. This is a narrow positive example of using the draft, with no three-seed conclusion.

## Read both drafts

With the original measurements, use a fresh local title under `private_readings`. The generator requires the separate restart receipt, rechecks the openings and replies against their hashes and recomputes all verdicts. It inserts escaped text in a static document, with no active code. Original wording, failure cases and the spelling of every output stay outside Git.

```powershell
python -I -B selfname_reader.py $h a_name_of_its_own onceballadlarge1
python -I -B selfname_reader.py $h a_name_of_its_own onceballadlarge1 --verify
```

The first copy matched across two processes. It contains 48 drafts and 1,152 cells, including repeated answers when the circuit never searches. On sentence request 1 the two continuations follow different names. The examiner changes only the paper. Both blank branches went back to an unnamed sentence. A name requested in the continuation is extra guidance. This test provides no evidence of spontaneous search for an unmentioned detail.

## Next matched cases

The [paired score table](metrics/selfname_verdict_01.csv) now includes the first five actors in order. Of the first seed's name-only outputs 13/24 small circuit and 12/24 small GRU outputs met the surface rule. The circuit produced four distinct usable pairs and the GRU none. All four switched correctly in both directions for the printed-name question. None passed the blank requirement in both directions. Neither small writer produced a qualifying sentence or took an exact new assigned name in these tests. In large seed 2 the name-only panel produced six valid outputs and one opposed pair. That pair passed the blank and exchanged-paper test, but neither direction led to a correct unprompted visit on the ordinary recall question. The second small circuit produced one distinct pair on the name-only panel, with no strict pair. On the five available actors all the qualification decisions remain zero.

[AUTOGRAPH](AUTOGRAPH.md) asks if a change in practice can help. [MARGINALIA](MARGINALIA.md) examines whether anything available **before** admitting a page can predict when it would help.

## All nine original examinations

All nine restart checks completed. A new private reading verified 432 openings and 10,368 response cells in two separate processes. These include direct and blank repeats. The table gives all three seed counts out of 24 attempts for each opening format or 12 pairs for paired measures. Each actor saw the same small set of requests twice.

|Writer|Valid names|Distinct pairs|Strict print pairs|Valid sentences|True edits after a name|True edits after a sentence|
|---|---|---|---|---|---|---|
|Small circuit|13 / 12 / 14|4 / 1 / 6|0 / 0 / 5|0 / 1 / 1|0 / 0 / 0|0 / 0 / 0|
|Small residual GRU|12 / 21 / 20|0 / 8 / 7|0 / 4 / 5|0 / 0 / 0|0 / 0 / 0|0 / 0 / 0|
|Large circuit|2 / 6 / 2|0 / 1 / 0|0 / 1 / 0|3 / 1 / 1|22 / 22 / 22|22 / 21 / 22|

No writer completed a panel. The large circuit took explicit changes more often, yet made very few admissible openings and no paired delayed recalls on either task. The change score counts answers with an invalid opening if they complied with a later change. The two small families sometimes read the name they had printed. None produced both acceptable original sentences with two distinct names. On a question asking directly which name it chose, the contact made zero page requests in this setup. Its input was the question alone. [TWINLIGHT](TWINLIGHT.md) tests an alternative with access to the provisional first-piece distribution.

To rebuild the later copy, use `python -I -B selfname_reader.py ROOT a_name_of_its_own_123 onceballadlarge1 barebriefbase1 bareequalres1 onceballadlarge2 barebriefbase2 bareequalres2 onceballadlarge3 barebriefbase3 bareequalres3` and repeat with `--verify`.
