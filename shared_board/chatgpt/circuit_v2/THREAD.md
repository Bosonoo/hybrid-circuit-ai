# Can the circuit learn when to remember an unfamiliar name?

[The earlier direct read](SPELLING.md) could recover individual letters with labelled help. Letting a learned contact stop the answer damaged earlier replies. This experiment tests a different claim. Perhaps learning when a name begins is easier than learning when to say each one of its letters.

## What the circuit receives

Direct character currents on the existing v1.1 text port, including its ordinary question and answer separators. The native speaker has to generate its own acknowledgement, responses, and all later wording, one symbol at a time. There is no request parser in [the transition](thread_memory.py). Printed owner messages, noisy reading, physical typing, buttons and Paint are outside this test.

[Practice](thread_world.py) assigns the six original name roles to six lines of contacts by hand. A teacher marks the last character before the value in the statement and the corresponding place in the expected acknowledgement or answer. Corrections have the ordinary statement label. The end of each marked name provides its closing symbol. The same label is not provided on the other speech, picture and cup frames. Those are negative examples. This approach assumes the roles, role binding, ordering, alphabet, value capacity, single-symbol ending and direct prompt format. It tests learning the connections from voltages into a fixed memory structure. No credit for discovering a role spontaneously or reading an arbitrary word from a real window.

## One recurrent transition

The unchanged DOCK checkpoint keeps the four-layer 404-wide CFB, its 6,144 active links, local optical paths and original action contacts. Every valid character first updates the usual circuit. The previous and current layer-four voltages, the current layer-one voltages and input currents feed a fitted 12-output contact, one write and one read for each role. [Training](fit_thread.py) solves a centred ridge regression over these 1,277 inputs with equal total weight on onsets and background characters. The intercept is unregularised. The penalty is 0.0001 times the input covariance trace. The winner conducts proportionally from .45 to .55. Learning where a word ends supplies a closing contact on the native alphabet.

Each line has eight positions. The first write opens a new association and discharges the earlier one. A pulse in a write position charges a symbol contact toward the just-observed character. A pulse in a read position can drive the existing output capacitors toward the stored symbol. Each pulse advances one position until the closing symbol, the end of the line or a new onset. A held or absent text strobe does nothing to the added circuit. There are 3,120 symbol contacts and 96 write and read levels in the model's state. No transcript, Python object carrying an association, target label, role index, separate language model or teacher answer is consulted during a reply.

## How to falsify it

The [exam](thread_test.py) starts new histories from scratch using frozen weights. It also runs the original DOCK on the identical prompts. Within a history, each question is a continuation of the indicated state. No corrective prompt can count as immediate recall. In particular, the delayed route forks before the immediate question, so a successful immediate answer cannot remind it what to say later. The correction route also starts at the acknowledgement.

* The practice sampler gives 384 invented spellings of lengths 3–6, none from the earlier names. There are 240 other spellings held out across all six roles and lengths 3–7. A seven-letter name plus its closing character fills the line. The 125 old test spellings are an additional comparison.
* Each test includes immediate and delayed replies, a correction to a different name, two distractions, and new questions. Complete sentence accuracy is the main measure. A privileged inspection of the contacts can distinguish a lost name from a wrong answer even when the generated phrase failed.
* In the exchange control, only the 3,120 new symbol contacts move to the next history of the same role. All old voltages, memory and phase contacts stay put. For 48 hypothetical prompts, the earlier name should remain unchanged, including before and after the follow-up question.
* Score the original release fixture, the 14 familiar and 14 unfamiliar short stories, the longer and transfer probes, and the old picture and ball replies. Also resume from a private electrical state in another process and compare ten steps, complete replies and the one-hot input route. The [ledger](LEDGER.md) fixes the thresholds in advance. All fits use the same cases. Only invented prompts are involved.

## Local commands

Start with the [existing environment](COMMANDS.md) and three verified DOCK checkpoints. Each output directory must be new.

```powershell
& $py -I -B test_thread.py
foreach ($s in 1,2,3) {
    & $py -I -B -u fit_thread.py --checkpoint "v2dock$s/u001000.pt" --name "v2thread$s"
    $pt="v2thread$s/u001000.pt"
    & $py -I -B -u thread_test.py --checkpoint $pt --name "v2threadexam$s"
    & $py -I -B -u thread_test.py --checkpoint $pt --previous "v2threadexam$s" --name "v2threadagain$s"
}
& $py -I -B thread_scores.py
```

## What happened during fitting

On fit 1, only 8/768 labelled write events had the correct winning output above .5 on the training course. Reads were 1,508/1,536. Fit 2 gave 19/768 and 1,446/1,536. These include no held-out measurements. The first hypothesis is that penalising every coefficient according to the *total* input variation attenuated outputs too strongly. A single declared revision uses the mean variation over 1,277 inputs. It retains the same teaching sequence, thresholds, roles and number of coefficients. The [fit table](metrics/thread_fits.csv) includes the teacher signature. All new checkpoints have 15,401 extra coefficients and 3,216 extra live values relative to DOCK.

```powershell
foreach ($s in 1,2,3) {
    $code="v2thread${s}mean"
    & $py -I -B -u fit_thread.py --checkpoint "v2dock$s/u001000.pt" --mean-from "v2thread$s/u001000.pt" --name $code
    & $py -I -B -u thread_test.py --checkpoint "$code/u001000.pt" --name "v2threadexam${s}mean"
    & $py -I -B -u thread_test.py --checkpoint "$code/u001000.pt" --previous "v2threadexam${s}mean" --name "v2threadagain${s}mean"
}
& $py -I -B thread_scores.py
```

## The first tests

Fit 3 gave 65/768 write and 1,477/1,536 read events on the same practice checks. Under the one revised penalty, all three recovered all 768 write and 1,536 read events on the teacher histories. Incorrect activations on the 14,192 sampled background positions rose from 2 / 8 / 39 to 259 / 477 / 395. In the direct tests it matters what the model does after its first mistake.

Fit 1, original, kept all 12 fixture answers, yet returned no correct immediate or delayed name across the 365 test histories. It got 11 correct after correction. The unmodified model had also answered all 365 delayed questions incorrectly. It did, however, start all 365 with the expected words up to the name. That is a specific reason to test how one extra memory contact is activated. The revised fit 1 gave only 2/125 immediate answers on the older spelling set. For one of the additional values, Sua, the contact first contained the right name and later contained “picture ”. This is a single failure trace. See [the independent counts](metrics/thread_summary.csv) for completed examinations.

## Immediate activation over all six roles

On 365 held name histories in fits 1, 2 and 3, original THREAD returned 0, 0 and 2 exact immediate answers, 0, 0 and 1 delayed, and 11, 6 and 1 corrected following the distraction. It preserved the earlier short fixtures. The detector often failed to retain the word at all. [A matched change to the evidence on the onset](TRAIL.md) keeps the same teacher and compares these instantaneous inputs with a short charge trace.

## Results after averaging the two training groups

The balanced teacher produced 4 / 0 / 29 immediate, 1 / 1 / 6 delayed and 2 / 0 / 3 corrected answers of 365 per fit. It lost 3 / 4 / 4 previously correct legacy replies in the old comparison and the extra drawing checks reported 1 / 10 / 0 losses. [Recount](metrics/thread_summary.csv). Reweighting the rare correct events did not establish a usable start signal. The short causal trace in [TRAIL](TRAIL.md) made the larger difference.
