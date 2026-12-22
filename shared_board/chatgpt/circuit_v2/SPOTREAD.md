# Once the writer opens its page, which word wins?

[Registration](LEDGER.md) · [Physical visits](SERIALDESK.md) · [Questions](spotread_cases.py) · [Interventions](spotread_run.py) · [Checks](test_spotread.py) · [Scorer](spotread_scores.py)

Reaching the right application, getting evidence from it, identifying the right detail and delivering the answer can fail separately. The first writer opened its own page when the name was asked first on every draft in both forms. Three familiar answers and one new one met the name criterion. That prompted this diagnostic. These four cases are development evidence.

## Common state

Take the simulator history in which the name question comes first, followed by the job question. Restore the state saved immediately after the second reply and verify its digest. Check for a legible view of the actual document, no intervening second visual read and an unchanged copy of the owner's brief. The contacts contain 16 words per surface, each with a 32-current key and ten 16-current pieces. If the page was never read or the state is missing, keep the opportunity and count no success. The reply being examined happened *before* that snapshot. The assay asks what the retained bank can express. A mismatch with the original typed reply could also involve the underlying writer's language output, mixed readout, formatting, intervening history or device delivery.

Feed the retained word reader the same calibrated question features the optical reader would produce on an error-free line. Check its learned three-way source choice against the first turn's recorded voltages. No new eyes or key events run here. Compare six question forms for each of the name the author chose, the requested occupation and requested object. The first two forms are from the physical visits. The other four per role are held out. The writer need not have written a correct story to get credit for recalling a word. An invalid opening can never earn a chosen-name hit.

## Diagnostics

- Allow all stored words to compete.
- Silence the non-selected half only when the source classifier is decisive. A general decision leaves both available.
- Reverse that signal. This tests sensitivity to the source.
- As an examiner-only bound on the usefulness of a correct source label, silence the opposite half according to the answer role.
- Present the corresponding earlier question on the same bank. That substitution knows which earlier question to use.

Compare all 4,096 answer voltages through the first stop. Record the properties of the free winners and the smallest winning margin. Ties within 1e−6 fail. Score exact piece sequence including stop and decoded text separately. Report whether the proposed answer occurs on either surface, the highest individual contribution, aggregate charge from each, repairs and newly spoiled answers. Compare with the first physically typed answer only on its own question. A shared spelling across two surfaces does not identify its causal source.

For each observed-state form, the predicted restriction needs at least three more exact answers on 48 new comparisons, at least 75% recall for actually present valid names and at most one new loss across the held request facts and earlier probes. Require all large seeds. There are four starts per actor, repeated for both observed states and different questions. All inputs and interventions stay outside any live application.

## Reproduce

Use the original SERIALDESK restart and GLANCEBACK parents. For each family (`onceballadlarge`, `barebriefbase`, `bareequalres`) and each seed 1–3 run the same commands.

```powershell
& $py -I -B test_spotread.py
& $py -I -B spotread_run.py $h onceballadlarge 1
& $py -I -B spotread_run.py $h onceballadlarge 1 --restart
& $py -I -B spotread_scores.py
```

The second process restores in reverse order, with no fitting. All responses and page contents remain private. No external data, actuation or paid resources.

## First 52M reader after restart

[Held questions](metrics/spotread_summary_01.csv) · [Word choices](metrics/spotread_scores_01.csv) · [Restored sources](metrics/spotread_states_01.csv)

The file contained all three qualifying opening names. For the first physical question the earlier wording reproduced all three. Two fell away on rewording even though the reader picked the page. The highest individual charge moved from the first word of the page to the ninth and seventh. The first failure's decoded spelling matched the actual printed error. The other proposal did not exactly match what was printed. A fourth draft never supplied an eligible name.

The further questions yielded 35/48 before intervention on each set of four states. There were **12/12 available names**, 13/16 occupations and 10/16 items. The failures thus changed with wording. Predicted source restriction again gave 35. Opposite restriction gave 11. The examiner's source gave 38. An examiner supplying the corresponding familiar question gave 44, nine repairs and no losses. The remaining four were questions about the invalid name.

The restriction failed. The two sets of states repeat the same drafts. A good contact on an examiner's paraphrase gives a learning target. It earns no credit for a typed reply.
