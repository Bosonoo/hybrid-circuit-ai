# WORDBRIDGE • the same subject can invite two different replies

## Decision before fitting

In TWINLOCK the selected word was correct in all three worlds on 285 of 288 familiar requests across electrical readers. This fell to 70 on rewordings while the accounts and task requirements stayed the same. The number of links mattered less. Does learning to separate **what the question is about** from **what to do with it** help when the request is new?

Here is the intended distinction. Suppose a scarf is in a box in a cupboard. One message names the scarf and asks for just that word. Another names the same item but asks for the last place. On a third screen the owner withdraws the question. The item is also named when the account does not mention it. In that case repeating the word is still possible but the location has to be withheld. This asks several things of the same reader. An examiner scoring possible replies is not an input to the circuit.

### Comparison

Keep the existing 52M writer's word currents, Keep deposits, QUILT command circuit and all previous controls. Begin at each original QUILT fit. Compare Frozen and two training courses, Attached and Independent. No additional parameters. For 128 practice batches use the original 64 rehearsal examples and new crossed practice from TWINLOCK, plus 32 short decisions. A new example has a clause naming a subject and a clause specifying the task. Include matched cancellations. Use only one or two links in added practice.

Both new courses have identical histories, nouns, tasks, target contacts, clauses, frequency of individual words, total words and optimization schedule. In Attached, the lead-in containing the subject is predictive of the role. In Independent, reuse the same lead-ins with the **opposite** task on half of practice. Change how clauses are paired while preserving their marginal frequencies. The new messages do not contain the correct location. In either version, the second clause alone specifies the task. One common batch width. No help on any evaluation. Include a simple control for the unmodified QUILT reader. Compare RC with the GRU on the same messages. I predict Independent will improve **new combinations of the clauses**. Whether this transfers to freely reworded owner requests is a separate, harder question.

Train only the reader. Adam at .0015 reset per run, 512 updates of 112 requests, unit weights on action, position and earlier evidence targets. Clip at 1. Four shuffled passes of 128 batches. Save at 100 and repeat through 110 exactly. Score 512 only. CPU one thread per process, three starts, no new cost, no devices, local private inputs. Stop if nonfinite, replay fails, free space under 17 GiB or a fitting or exam phase exceeds 3,600 seconds per condition. Preserve every result.

### Test before any speech

Generate fresh worlds from a disjoint seed and a vocabulary held out of the added practice. No matching earlier complete world allowed. Give two worlds with opposite destinations and the same words, plus a third withholding the subject. The identical account, chosen word and question must work in all three. Use one and two links on half, three and four on the rest. Repeat on exactly the same histories with **new combinations** of practice clauses and separately with **new wording**. Preserve the same reference for both requests in a group. Neither full test message nor a new wording frame may be in either course. Report which familiar parts recur and when vocabulary was seen before. The two versions of a history and the three fits are repeated measures.

Score the 48 groups at each depth range and wording. Require all three histories, quiet while learning, correct position, literal spelling and path answers through stop, correct withholding on the missing subject with correct intent and address, and a quiet unchanged withdrawal. Also count correct request meaning, correct word position, endpoint availability before veto, spurious replies and changed state separately. Repeat with the final strength feature removed on question turns only. Retest the QUILT retention suite against the original records. Verify exact states and decisions in fresh reverse-order replay. No wins by blanket refusal.

* Evidence for the pairing hypothesis requires at least 16 extra complete groups out of 96 on recombination against Attached on **every** RC start. For the further claim of transfer require another 12 or more on new wording out of 96 per start. Report earlier TWINLOCK wording on these same checkpoints separately from these new tests.
* A candidate for an internal follow-up must additionally achieve ≥36/48 on **all four** panels with ≥46/48 withheld missing answers in each, no withdrawal replies or changes, no decrease larger than 8/360 on QUILT, zero earlier opening violations and no increase in earlier unwanted answers. Compare losses as well as gains. No previous gate may be reopened with this score. No claim about autonomous speech, safety or transfer to the hand.

Negative or tied gains on the new wording mean that pairing did not earn credit for flexible language here. Finding the right subject does not establish competent answer generation. If simple diversity alone suffices, favour the simpler course.

## Result • both courses learn familiar clauses, neither solves new wording

All 12 training histories (512 optimizer steps per fit) and 18 final conditions verified. [Public decisions](metrics/wordbridge_decision_001.csv), [panels](metrics/wordbridge_panels_001.csv), [retention](metrics/wordbridge_retention_001.csv). This is the internal reader, at most 96 distinct groups made from 288 histories. For each score require the whole group across opposite destinations and the missing subject, including literal use and a withdrawal.

|Reader|Pairing|Familiar parts recombined /96|New wording /96|Earlier QUILT groups /360|
|---|---|---|---|---|
|RC|Original|0 / 0 / 0|0 / 0 / 0|234 / 217 / 189|
|RC|Attached|77 / 82 / 72|5 / 0 / 3|234 / 200 / 194|
|RC|Independent|77 / 83 / 74|7 / 0 / 3|240 / 199 / 196|
|GRU|Original|0 / 0 / 1|0 / 1 / 0|196 / 209 / 199|
|GRU|Attached|76 / 83 / 75|1 / 1 / 1|202 / 200 / 227|
|GRU|Independent|80 / 83 / 78|2 / 1 / 1|207 / 199 / 221|

My prediction of an Independent advantage failed. Electrical gains over Attached were 0 / 1 / 2 groups, and 2 / 0 / 0 on new wording. The controls failed too. Independent on recombination got both real destinations on 96 / 96 / 95 groups. With new wording the same accounts gave 48 / 30 / 39. At the same time there were 51 / 43 / 70 replies on the 288 new withdrawal branches. Even the old unwanted or unsupported count worsened on the first start from 30 to 58 out of 672 opportunities across two kinds of decision (480 withdrawals plus 192 unsupported references). Do not reuse the best start in a companion.

The first unit test expected every introductory clause to end in a period. One was a question. The test now compares the full prefix. No model or test wording changed. Replay passed in a different process and fork order. CPU only, no charge. Use the earlier QUILT sources and the following commands.

    python -I -B wordbridge_cases.py
    python -I -B test_wordbridge.py
    python -I -B wordbridge_fit.py INPUTS check 1 2 3
    python -I -B wordbridge_fit.py INPUTS pre 1 2 3
    python -I -B wordbridge_fit.py INPUTS fit 1 2 3
    python -I -B wordbridge_measure.py INPUTS exam 1 2 3
    python -I -B wordbridge_measure.py INPUTS repeat 1 2 3
    python -I -B wordbridge_measure.py INPUTS grade 1 2 3
    python -I -B wordbridge_counts.py

The last command needs only the public measurement files and the local scripts.
