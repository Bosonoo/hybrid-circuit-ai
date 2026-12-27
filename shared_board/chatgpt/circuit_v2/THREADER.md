# THREADER • one subject through a change of question

## Registration before training or seeing BATISTE or SKEIN

There is a direct architectural reason to expect a problem. In [the existing mixer](brocade_cell.py) the **address** used to ask the binding bank depends on words on this line. Other voltages can still carry the subject. The address itself must stay the same when the turn is the same. When the request changes between “first” and “second”, the two identical questions “Who has it?” cannot direct this address differently. [BATISTE](BATISTE.md) will test for a behavioural deficit and [SKEIN](SKEIN.md) will try a timed intervention. Whatever those results, do not give the new actor a question clock, the correct selection or an examiner-supplied address.

### Intervention

Add 64 signed numerical values to the PATCHWORK Mixed plus TREADLE Carry writer. The **address only** of what the circuit selected can persist. No word tape, previous string, candidates, role names, correction or turn index are kept outside the model. It is the model's intended selection from the **request**, so an incorrect spoken answer and correct later response can coexist. This is different from rereading what it typed. One live transition. Only direct synthetic messages here.

Use the 39 existing surface values per word. Observe all of the received line at its end. An ordered RC sweep in each direction modulates the current through each local word. Project onto a word competition, an additional contact for the earlier subject, and currents for the same first five response alternatives as UPBEAT. All use the same voltages. Only these new connections adjust. The 52M parent still advances and produces every symbol with the original lexical competition, including masked proposals and silence. Adjust the **first** competition only with the same bounded positive gain 22. No change to later speech or learned memory deposition. Permit the new focus to modulate the query and the answer's ordinary item current. Quiet and ordinary drives should hold the earlier subject. Use a zero coupling for an exact parent check before the new connection. No hand-coded detection of pronouns at any point.

Controls for each of the three starts:

* Untouched Carry versus revised ordered circuit.
* Within the revised model, disallow the earlier address by zeroing only those 64 values before the read. Retain all parameters and ordinary state. Check a sham clone and transfer just the 64 values from the opposing decision in the same account on identical follow-up turns. This ablation cannot establish what a separately retrained system could do.
* Train a small GRU in place of **only** the two ordered sweeps, match the added parameters within 5%, state count and compute reported separately. Both methods get the same 32-example draws, supervision and optimiser steps. No claim of parity between different large pretrained language models.

### Lessons and limits

Use 256 batches of 32 turns, replay in a freshly permuted order for six epochs. Adam 0.004, clip norm at 1. Train on the action class and **the position of the relevant word or the need to use the earlier subject**. One cross entropy per active label, no target in the live inputs. Strong instruction supervision. Include opposing selections and both positions, names and places of an explicitly requested object, references to earlier selections, opening accounts, ordinary conversation, requests for prose and cancelled commands. Use the original word features from the frozen writer. No practice on any held selection request, challenge follow-up or account. Balance associations separately in the exam. Material here is synthetic.

All three starts. Save updates 100 and 1,536, independent resumption matching 101–110, use only the final step. CPU one thread, one hour per process. Below 86 C and 6.5 GiB allocation in local GPU trials, one hour per variant per execution, 17 GiB free floor. No rental, data downloads or desktop. Compare actual outputs in separate fresh-process executions with batch order reversed. Unverified cases receive no credit.

### Exams and decision

1. Keep the [24 original accounts](batiste_cases.py) and 96 opposite choices for direct comparison. Four turns after the account. Ask for a selection, then ask for its holder and location using pronouns alone, then cancel. Measure initial word selection, response, both facts, all permitted and withheld outputs before and after the mask, all four alternatives together, and spill into the wrong subject. Include exact address exchanges on these histories. A narrow effect requires ≥48/96 complete, ≥24 net over untouched and ≥24 net over erased on each start, and ≥12/24 groups entirely correct. Require ≥24 more **donor** fact pairs with exchanged versus sham, while the initial answer and recipient state at exchange are preserved. Untouched and erased must each have no fewer prohibited or masked turns than the candidate for an operational gain.
2. A second deck must include 24 new accounts, four fresh opposite requests each and three branches from the same saved choice. Continue with two fresh implicit questions, explicitly change focus to the *other* object then ask for that location implicitly, or interrupt with a cancelled request mentioning the other object then return to the first. End in a further withdrawal. Require ≥72/96 complete on **each** branch, ≥16/24 fully correct four-way groups per branch and zero unauthorised or out-of-alphabet attempts in every start. Also measure joint success of all three branches. No promotion without a separate retention and keyboard check.
3. Before paying for the full trial, examine only the learned subject and intended first action on the new deck. Require both the correct selection position and quote class ≥60/96 and both implicit reads with the correct class and earlier address ≥60/96 on two RC starts. This is supervised evidence only. Test all starts and controls if informative. Report neutral drift and mistaken approvals. The cost decision is independent of any gain on the first reused deck.

I predict correct subsequent answers will increase for opposite commands even when the nouns in the two accounts are the same. I expect the exchange to change the later fact pair in the intended direction and both recurrent forms to improve. I expect interference when cancellation mentions a different object or questions are reworded. A high subject score without more complete histories is a failure. No clinical or subjective interpretation.

### Implementation lock

[Cases](threader_cases.py) and the two [sweeps](threader_cell.py) passed the preflight on all starts. Full tables `fde5c7be5aa0f1f39922fe8628d76bdbae1f3e0e6c5c8f4680a4ac49e9e632d8`. Admission contacts `b22a021e7cb8bc7a2adbd0f7bac7f64ed2902d08da2e5d9189f5810d67227ba7`. Practice 5,116 / 5,117 / 5,127 distinct turns, no overlap with any of the 351 distinct messages in the two exams. The balanced triples share many words. Each batch includes 12 requested words, 4 names, 4 places, 6 withdrawals and 6 ordinary lines. The 20 positive turns have a second target on word position or use of the earlier address. Held names or sites from twelve additional aliases only occur on half of the new accounts.

The RC sweep has 48 values per direction, the GRU has 38. Added coefficients 25,239 versus 24,635. The carried state is 64 in both. Six end-of-line outputs support the previous five first-contact scores plus the earlier address as one alternative to the current word positions. Blend toward the proposed subject by the positive part of the highest of the three active probabilities minus the highest of quiet and ordinary. The same strength blends the new read address against the prior author's ordinary one. Neither the action nor the address is set by the examiner in the intact condition. A zero initial final projection preserved neutral currents and the test verified padding, gradients, authority of input channels and numeric bounds.

    python -I -B threader_cases.py INPUTS
    python -I -B threader_cell.py
    python -I -B threader_fit.py INPUTS pre 1 2 3
    python -I -B threader_fit.py INPUTS fit 1 2 3

### Before spending time in the large writer • failed

[Six fits](metrics/threader_fits_001.csv) reproduced their ten restored updates and 3,600 decisions. [Admission table](metrics/threader_screen_001.csv). The ordered RC intended to say the correct word and selected its site for **95 / 95 / 96 of 96** first requests. GRU 96 / 96 / 85. However both implicit control signals were correct on 48 / 36 / 72 of 96 for the RC and 56 / 12 / 48 for GRU. Only one RC start met both requirements, below the minimum two. Start 2 even had 34 unintended positive drives in the two negative sets. Do not run the original author test on these fits.

The 96 follow-up pairs in this screen repeat **only four wording forms per role**. The desired subject when there is no fresh item is always the earlier one. On “At which place is it being kept?” the first two intended to name a place but used the first word as the address. The third did refer back but wanted to give a name. On “And where is that object now?” only the last ordered circuit got both decisions right. This predicts risk to a reply and says nothing about timing the use of the correct earlier subject in a complete history. My expectation of a gain in delivered replies remains untested.

    python -I -B threader_measure.py INPUTS exam 1 2 3
    python -I -B threader_measure.py INPUTS repeat 1 2 3
    python -I -B threader_measure.py INPUTS report
    python -I -B threader_sums.py
