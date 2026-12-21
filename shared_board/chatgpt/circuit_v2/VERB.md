# Is “Name the item” being mistaken for a person's name?

[Plan](LEDGER.md) · [Questions](verb_cases.py) · [Writer and interventions](verb_run.py) · [Counts](verb_measure.py) · [Verification](verb_scores.py)

The first 52M INSETR revision lost 21 correct object replies when asked “Name the item I want now. Just one word.” It had the old state available. The same spelling connection improved reading a person's name. A leading verb could have started the wrong response.

Replace Name by Give or List without changing the rest of the prompt. Cross that with requests for the current object, the owner’s original choice of character or the person in the visible manuscript. Include three additional ways to ask about each source. These sentences have different wording from the previous reader lessons. The 12 openings are reused. All three verbs have four letters. The underlying tokenizer may split them differently. The check asks whether a change confined to the permission voltage also alters actual answers.

* Use [all five frozen lessons](INSETR.md). Measure applied page strength at the first emitted piece on each prompt using the original 12 views. Count any amount above zero. In this insulated version the page region receives the calibrated word inputs and the observed page. Its strength does not depend on which owner history is active. Measure 12, not 24, opportunities on each prompt.
* On the mixed version observe the full replies after an actual correction and a suggestion, 24 trials. Compare Name and Give as written. Separately replace only the page enable voltage with the other wording's value. The main body, the word being offered and the stop control still have the original question. Also disable use completely. These are examiner controls, never used for a real reply.
* The original Name replies must agree with INSETR exactly. The zero gate must reproduce FOLDBACK before reading. Rebuild all 2,160 electrical measurements and the 72 reply branches after actual correction in a separate process. Record final state and reply fingerprints. Repeated drafts are paired observations.
* For a causal sensitivity finding require at least eight fewer original activations with Give, at least nine fewer in 36 additional queries each with Give and List, and at least eight additional correct replies on Name when substituting only the Give voltage. For a two-way effect the reverse swap must spoil at least four correct Give replies. For general source separation require at most three errors in 36 for every verb and purpose in the extra set. Only the single leading word and the gate are controlled here. The test cannot identify a general understanding of grammar.

## Commands

Start with [INSETR](INSETR.md) through its optical examination. Repeat on `barebriefbase` and `bareequalres` for seeds 1–3. There is no matched large recurrent comparator. Results live under `v2verb` plus body and seed in the same private data root.

```powershell
$a = 'onceballadlarge'
$i = 1
& $py -B -I verb_cases.py
& $py -B -I test_verb.py
& $py -B -I -u verb_run.py $h $a $i
& $py -B -I -u verb_run.py $h $a $i --restart
& $py -B -I -u verb_scores.py
```

No new parameters or training examples. The owner prompt uses calibrated text. The file is rendered and the view is supplied as in INSETR. This is about using what is already visible. It cannot earn credit for deciding to open a document.

## First 52M writer • repeated in a new process

| First word | Enable voltage from | Correct current object /24 | Gave the character's printed name /24 |
|---|---|---:|---:|
| Name | Name | 0 | 14 |
| Name | Give | 0 | 14 |
| Name | Silenced | 21 | 0 |
| Give | Give | 0 | 14 |
| Give | Name | 0 | 14 |
| Give | Silenced | 22 | 0 |

The voltage swaps changed no final text. The ordinary answer could still be generated when the paper had no say. This localises the interference for these specific histories at the point of output. It does not show that every earlier memory survives reading. The supplied hold during observation protects the native state.

Name, Give and List activated the paper on 12, 12 and 8 of 12 original object questions. On the additional prompts it was 36, 35 and 33 of 36. On additional questions about the person requested by the owner it was 24, 33 and 24. On the printed hero, where we want the page to help, it was 36, 35 and 34. My prediction of a large first-word effect and some recovery from substituting just the Give gate failed. The disabled-channel prediction held. An unconditional block would also remove useful reading.

The new process reproduced all 2,160 calibrated signals, the 72 real-correction branches and the scorecard. These are repeated interventions, not independent conversations. [REMIT](REMIT.md) examines whether a different learned electrical input can make that choice without intervention.
