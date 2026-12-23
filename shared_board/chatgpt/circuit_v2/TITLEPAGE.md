# TITLEPAGE • Did the writer know who should act before it wrote the wrong person?

Freeze this diagnostic before reading any full CHAPBOOK result. Examine the three trained authors per seed and the original 52M control. Keep the masked readings first in each seed. No new fitting, rental, parameter search or device use. All parent marks, numerical inputs and local replays must agree. This is a privileged intervention study. Its forced prefixes, name and tool alternatives, question metadata and training probes are forbidden in the writing test. There is no matched 52M GRU.

For all 96 requests per fit, consider the 40 familiar settings with held names and eight unseen-setting assignments per wording. Cases repeat across models. At the start of the reply read the saved training-only classifiers of all 12 names, 12 tools, 12 scenes and seven purposes. Also compare the correct and competing name from the request, and separately the two tools. This is a diagnostic of what is accessible to those taught outputs. A failure cannot rule out information elsewhere. The random untrained heads on the original model remain controls.

Construct one synthetic example from the practice generator at each held request, using writing seed 701603 + j and incidental detail j modulo 12 throughout each quartet. On identical reply prefixes examine the first differing piece when (a) ownership alone changes so the expected name switches and (b) ownership and need change so the person stays and the problem switches. The second piece comparison can concern the wording of the problem rather than the instrument. Also test (c) a short new frame, “Before leaving, {hero} reached for the {tool}.”, at its first tool difference with the same hero. Check both directions of every pair. The tool test provides the correct actor and still has to distinguish the instrument. Report explicit ties, full vocabulary ranks and legal ranks, model stop and correct probabilities at temperature one, and actual unaided writing outcomes separately. Do not infer fluent prose from a contrast between two tokens.

At each position keep the account, current voltage, previous words, order and all other state fixed. Measure logit changes with the 128 held reply currents intact, zeroed, replaced by those of the opposing assignment, and replaced by those of a different assignment with the same correct answer. Include the path disabled and an identical sham. In this implementation the held currents reach the spelling layer, never the parent transition directly. Test the calculated effects against fresh full forwards with exchanged currents, including control cases where the original zero return has no effect. Require the same numerical records across processes. A learned bypass is allowed even if a diagnostic head reads the right name.

Register a useful decision path only for the trained versions. In each of the two held wordings on each seed require 14/20 or better strict paired preferences on familiar settings for both name and tool. Each pair has to change the winner in the correct direction at margin >0.0001. Require a loss of at least eight correct pairs from opposite transplants and at most two from same-answer replacements, separately by channel. Also require 2/4 pairs correct in both held settings together and at least 24/40 right person and instrument together in the unaided story on each wording for transfer. Assess the predicted problem phrase separately. For a specific expression failure require 32/40 exact supervised readings of that channel and at most 20/40 correct unaided first mentions on each wording for all three seeds. Predict strong device information, lower name binding, and insufficient name transfer. Log repairs and spoils, include failed replays and withhold all raw writing. Control measurements do not alter the earlier acceptance criteria.

[Original course](CHAPBOOK.md) · [Masked reading](DUSTJACKET.md) · [Owner and response boundary](chapbook_cell.py)

## Protocol and replay

One branch at a time can be examined once the seed has all four returns and its 40 masked readings are locked. Use the isolated one-thread CPU environment with `CIRCUIT_V2_HOME` set to the private root. Execute from this directory. The public checker needs neither a GPU nor the checkpoints.

```powershell
foreach ($i in 1,2,3) {
    foreach ($a in 'original','plain','focus','contrast') {
        python -I -B titlepage_run.py $env:CIRCUIT_V2_HOME $i $a exam
        python -I -B titlepage_run.py $env:CIRCUIT_V2_HOME $i $a replay
    }
}
python -I -B test_titlepage_public.py --public
```

[Cases](titlepage_cases.py) pair owners with indices 0/1 and 2/3 for the name comparison. They pair 0/3 and 1/2 for both the problem and tool probes. The same-answer control uses the other pairing. [The intervention](titlepage_cell.py) changes only the 128 proposal currents entering the final step. It checks every other parent state against the disabled read, and checks the held proposal against independently reading the whole request. Each of six conditions actually runs the final transition. A second calculation multiplies the proposed change by the ordinary vocabulary projection and adds it to the response with that return disconnected. The two numerical results must agree to 0.0002 or better on all 4,096 logits. Hold drift must stay below 0.0001. Use the actual forward for decisions. Opposite loss is net, same-answer loss counts each previously right pair spoiled. No threshold is tuned to these results.

Two unrelated practice quartets were run with the tiny local rehearsal. Maximum discrepancy in the second calculation was 0.00000382. Repeated measurements matched exactly. The affirmative and negative constructed cases in the [public checker](test_titlepage_public.py) exercise the thresholds with no model. The [private report](titlepage_scores.py) joins the text-free [recounts](titlepage_totals.py) to actual [CHAPBOOK](CHAPBOOK.md) drafts by receipt. A token preference is a forced comparison. The two-answer diagnostic never supplies a word or branch to a scored story.

## Rebuilding the measurements

The first combined export stopped because its scorer requested the two piece numbers that the run intentionally omitted from each returned row. The corrected exporter reconstructs the pair from the registered text cases and tokenizer. It verifies the input dimensions, entire padded input digest, shared-prefix receipts, settings and ordered pair digest before retaining the two separate numeric fingerprints. The restored models, raw measurements, split, predictions and decisions are unchanged. This correction concerns only the measurement export.

## Seed one • 23 December UTC

The three trained versions scored 40/40 for the request type in both wordings. On common wording plain, focus and contrast had 7 / 8 / 7 right internal person predictions and 19 / 17 / 21 device predictions. All had 3/40 joint head hits. The same three versions under the reworded questions had 11 / 13 / 12 on the person and 14 / 12 / 15 on the device. The random parent probes are controls. These are predictions with a supplied training category, separate from what is written.

| Writer | Person both | Problem both | Tool both | Reworded person both | Reworded problem both | Reworded tool both |
|---|---:|---:|---:|---:|---:|---:|
| Original |1|0|3|5|0|6|
| Plain |1|4|5|4|5|6|
| Focus |1|11|12|4|9|9|
| Contrast |0|12|11|1|8|10|

Out of 20 with opposite outcomes and the common prefix supplied. On these panels, all opposite-transplant net drops and same-answer spoils were zero. The trained reader can recognise the kind of request. The spelling problem alone does not account for the low person predictions. Neither the pathway nor the expression test passed for any channel. The stronger device signal I predicted is weak compared with the gate. Check the exact training prompt separately in [HEADWORD](HEADWORD.md).

## Second set of writers

The three trained policies chose story intent correctly on all 40 familiar requests each. Plain, focus and contrast chose the correct setting 40, 28 and 34 times, tool 28, 18 and 26 times and person **1, 3 and 1** times. Against only the opposing name their preferences were right 20/40 each. The original readout was untrained. Those three trained policies mentioned the person on 20, 21 and 11 of 40. The shared mention can be incidental. Correctly detecting that it is time to write a story still leaves the central actor unidentified. On reworded assignments the person scores were 3, 3 and 2 of 40. No preregistered decision passed. All four comparisons reproduced in fresh local processes.

## Third set • direct-text internal predictions

On the common set of 40, plain / focus / contrast got 4 / 5 / 4 people and 10 / 12 / 12 tools on the internal training projection. On the far set, people 3 / 1 / 4 and tools 4 / 4 / 4. Every trained policy still identified the story task in every one of these tests. All four original and fitted paths replayed. Correct first mentions together on common were 7 / 9 / 7, on far 2 / 11 / 4. Those free hits differ from the diagnostic. The internal predictive path, person gap and device gap tests all failed across the three seeds. This last complete set came after the snapshot 83 table cutoff.
