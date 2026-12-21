# Does permission to continue depend on the wording?

Change one thing at a time. The first 52M [rescaled writer](RANGE.md) got thirteen of 32 immediate continuations on the additional panel, all on two of the four new forms. Each form had different authorship histories. Four starts were never valid. Even a perfect writer on the remaining stories could look different if those errors were unevenly distributed.

[Plan](LEDGER.md) · [Simulation](samepage_run.py) · [Scoring](samepage_scores.py) · [Tests](test_samepage.py)

## How to read the experiment

Take the exact 16 additional requests, two opening draws each. Reproduce the previously recorded state, sampling stream, discovery, visible signal and menu. Use **every one of the eight requests from the two held sets on every history**, before and after an unrelated story. The first four are `NEXT[1]` in [coda_cases.py](coda_cases.py). The next four are `CONTINUE` in [earmarkr_cases.py](earmarkr_cases.py). Use the earlier real opening proposal, even when invalid. The message is rendered and checked against the glyph reader. The task and layout are supplied in the simulator. No movement, active gaze, click or typing can earn credit here.

Each first choice is free. Restore copies to ask what the circuit could have proposed directly, and what it would propose after seeing either the actual or the altered first line. Use identical states, answer contacts and sampling streams through each fork. The changed page has the same hero and the next object in the ordered list of four. This uses the displayed contents without telling the actor what they mean. It does not test resistance to malicious edits. Openings without an accepted initial sentence stay in the denominator. The original wording must reproduce direct answers and the first interrupted choice and file response exactly.

* **Raw** means that the model's unassisted provisional answer was right even if the menu was wrong. **Direct** also requires choosing Write. **Offered** means that first being shown the file led to Write and the correct words. **Responded** requires the original menu and the appropriate words following that choice.
* **Repair** and **spoil** describe exclusive opportunities. Only the offered page would be right, or only the unaided answer would be right. Useful and costly count how often a spontaneous request for the file coincided with the respective opportunity. Moved requires the appropriate change in answer to the modified page on a useful read. Sensitive covers all correct voluntary reads including occasions when direct spelling would also work.
* The comparison labelled sham substitutes the menu from the next question history, wrapping around, preserving the prompt type, wording, draw index and interruption. It mixes existing counterfactual outcomes. No claim of an independently fitted control. The immediate and interrupted histories are separate panels.
* A silent interlude must stay quiet. Results require the quoted exact sentence, one of four possible actions. The 256 observations per condition cover just 32 repeated histories. A wording spread on these is a diagnosis, not another generalisation set. Only fresh prompts could qualify for that claim.

## Reproduction

From this directory use the [same environment and root](RANGE.md) and the completed `earmarkr_run.py` for each of three body types and seeds 1 to 3. All calls use the CPU.

```powershell
& $py -I -B -u samepage_run.py $h $a $i
& $py -I -B -u samepage_scores.py
& $py -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None,argv=['test','test_samepage','-v'])"
```
