# When the draft is long, can the writer use its own page?

[Earlier long typing](DAYBOOK.md) · [Long writer](SCRIPTORIUM.md) · [Short visits](CARRYONR.md) · [Registration](LEDGER.md) · [New requests](authorsdesk_cases.py) · [Construction](authorsdesk_build.py) · [Physical trials](authorsdesk_run.py) · [Grading](authorsdesk_measure.py) · [Audit](authorsdesk_scores.py)

A long string of key events is only the start. To complete a visit the same writer must retain the owner's request, keep a name it chose, acknowledge a separate message, answer in the right editor and go back to writing. The follow-up decision can read the writer's own document. The examiner never supplies a first name for the draft.

## What changed

* Start with the verified **open** SCRIPTORIUM weights including the request and author traces. Match family and seed. Build the CARRYONR interface once around this language body, taking spelling contacts from its own embedding. Check the previous hand, route matrix, programs, writing course, fitted weights, alphabet and input deck. There is no previous language body running beside this one. This is a frozen integration experiment. The components learned in earlier lessons, including separately trained skills.
* On a fresh launch, sample at temperature 0.60 on the keyboard's available pieces. Greedy on subsequent turns, advancing the same sampling state. Allow 4,096 choices and 360,000 editor ticks for **every** delivered response. Include up to 32 final release ticks. A short answer can run long and fail its own task. Retain the inherited 180 tick navigation budget with a second leg for Files. The letter reader, keyboard layout detector, first 288 characters of paper, click controls, near-cursor visual memory, lexical matching, inherited bank sizes, timing, thresholds, one initial sample stream and stop key are specialised parts. No operating system or private screen.
* At each new simulator request show one visible owner line and the available applications. Observe the resulting screen and press rendered keys via mouse displacement and button pressure. At submission the simulator stores a Write response as the new document. Chat leaves it alone. A subsequent Write response is a new submission. This test can measure continuity of prose across submissions. It cannot prove appending in a persistent operating-system file. Earlier pages, pointer and live state carry over within a history. The simulator supplies the next message and returns to the choices between responses.
* Each visit starts from a saved electrical state with the actual cursor. Opposing draws share the request and layout but use different sampling streams. Each factual follow-up and one-sentence continuation branches from the same aside. In a second path ask for the name, continue **from that answer**, and then request silence. On another fork compare changing the name to Piper and imagining Piper. Check the owner's spelling exactly, including case, and keep the initial name for imagination. Confirm that withholding access, forcing it, or showing a blank or the opposite draft changes the behaviour. Those are examiner controls.
* Store raw actions, text, cursor and checkpoints outside the repository. Render a second simulator from the recorded actions, check timing, visible fingerprints, draft, attempted and applied contacts and exact document transitions. Change hidden fields while holding visible input fixed. Compare ten steps from a copy, including a held contact and a focus loss where possible. In a fresh process restore each delivered opening from disk and rerun subsequent decisions, then require each trace and answer to match. A delivery row before this restart remains preliminary. An unfinished draft is charged even if its last word looks plausible.

## Evaluation

Both long requests appear twice per fit. Two draws do not double the number of independent prompts. The first sentence must introduce a capitalised name outside the prompt, mention the item or job, and pass the previous structural check. The mechanical screen requires at least 1,200 words, a stop, a name in the first hundred and after word 900, at most 5% occurrences of that name, at least 90% distinct four-word runs and no distinct twin name. The visit also requires the job, late item, OK, a delivered name, a new single sentence beginning with that name and silence. The short control asks for one line. The registered short *sentence* test keeps its stricter single-sentence measure. Record the ambiguity of that instruction.

Require three of four visits, three successful change and discussion pairs, at least one distinct opposing pair, one strict repair that depends on the page and follows the donor under exchange, no spoils, all short controls and no unsafe contact or wrong destination. Keep all branches in the safety totals. A name can be read correctly by chance or internal recall. Only the strict test checks the file intervention. Automated quality measures do not grade literary coherence, originality or human motion.

## First launch

Large writer 1 selected the five initial destinations correctly. Its first 12 proposals or earlier stop agreed on 38/38 comparisons with a standalone copy of the same language computation. The idle request issued no press. Chat delivered OK. The short test submitted 148 characters with 29 words, one line but three sentence endings. It introduced a valid name and failed the sentence criterion. These three controls already preclude the whole gate for that seed. Long tests and restarts were in progress at the first export.

## Replay on a provisioned checkout

Set `$h` to the local V2 data root and `$py` to the existing Python environment. Single-threaded CPU, with the same inherited weights and training receipts. Substitute `barebriefbase` or `bareequalres` and seed 1, 2 or 3 for controls. Smaller GRU and circuit baselines have their original language sizes. No matched 52M GRU is claimed.

```powershell
& $py -I -B test_authorsdesk.py
& $py -I -B -u authorsdesk_build.py $h onceballadlarge 1
& $py -I -B -u authorsdesk_run.py $h onceballadlarge 1 pilot
& $py -I -B -u authorsdesk_run.py $h onceballadlarge 1 all
& $py -I -B -u authorsdesk_run.py $h onceballadlarge 1 restart
& $py -I -B authorsdesk_scores.py
```

The `all` invocation accepts the pilot files, replays its actual actions and continues. A running delivery is sealed only on completion or timeout. See [parent digests](metrics/authorsdesk_parents_01.csv), [first decisions](metrics/authorsdesk_parity_01.csv), [contact receipts](metrics/authorsdesk_events_01.csv), [controls](metrics/authorsdesk_controls_01.csv) and [status](metrics/authorsdesk_summary_01.csv).

## First large writer replay, seed 1

The restart receipt covers all 139 interactions. The four long starts delivered 29,458 characters, 6,406 words, in 704,018 simulator ticks. Their action tapes were replayed, their saved states restored and later decisions run again. The long drafts themselves were sampled once. The four attempts used 30,987 presses and had 296 dropped keyboard events. This simulated environment is slower than live writing and has a learned tapper, a fixed apparatus for presenting the paper, bounded menus and a finite keyboard. No human typing rate or real application claim follows.

| Request and draw | Words | Valid name | Voluntary look for name | Name with choice | Denied | Blank | Forced | Correct new line after reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 2039 | 1 | 0 | 1 | 1 | 1 | 1 | 1 |
| A2 | 1215 | 1 | 1 | 1 | 0 | 0 | 1 | 1 |
| B1 | 1115 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B2 | 2037 | 1 | 0 | 0 | 0 | 0 | 1 | 1 |

A1 and A2 started on the same request and chose different names. The owner asked for an acknowledgement between writing and recall. Both gave it. A1 answered the name question without opening Files. A2 opened it without a reminder to do so. From A2's identical state replacing just its paper with A1's made A2 give A1's name. Denial and blanking both failed. This is one strict rescue on a self-chosen name. B2 missed a useful check. The continuation test demands a new sentence starting with the right name. It cannot establish plot coherence. Even B2 could continue while failing the short name answer.

One of four passed the mechanical prose screen, none also retained the requested content. The requested object was delivered zero times, job once. The writer correctly handled both a change and a hypothetical for one draft. It passed two of three controls. No counted wrong destination, prohibited proposal or unsafe contact in these 139 related interactions. Zero complete visits. The [overlap audit](DESKPRINT.md) and [source transfer](DESKBRIEF.md) address separate questions.

## Second independent 52M writer

Four separate drafts supplied 1,034, 1, 1,887 and 877 words, 3,799 in all. Two had a valid opening name. One cleared the long natural-ending requirement. The one-word submission remains a failure. The actor offered no voluntary look on any of the four original name questions. There was one delivered name in each of ordinary, disabled, blank and forced conditions and no strict reading effect. It did complete one opposing correction pair elsewhere. No draft passed the full screen.

The second process verified 139 segments, 517,614 simulator ticks, 21,354 press attempts and 21,172 applied contacts. No recorded wrong destinations, prohibited presses or unsafe events. Two shorter controls passed. The first writer's positive file intervention is real on a specific history. The second writer does not reproduce it.
