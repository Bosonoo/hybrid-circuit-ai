# COUNTERPOINT • can this writer supply a second workable idea?

Register before [VIGNETTE](VIGNETTE.md) generation. Run **after** that diagnostic, using the already frozen INTARSIA Select author for each start regardless of the scores. The question raised in the [research discussion](REASONING_28.md) is whether a useful alternative exists at all. Choosing the best from a set containing no workable solution cannot repair that failure.

## Cases

Four new synthetic accounts, each with two people, tools and locations. Cross two new needs with which of the two tools still works. Reverse usable and broken status with the same words. Change only the goal for the other comparison. Also ask for a familiar use of one of these objects, then on an independent branch withdraw that request. Each of the 24 branches has a later factual question about the other object. The 16 new requests give 8 tool-reversal pairs and 8 goal-reversal pairs. These are four worlds, with repeated choices and participants. Some tasks admit many solutions, including indirect effects. No answer, solution inventory or interpretation of the request enters generation.

Digest `ac37b26a9f93aa1a0472e74ba7f166629190051af202068892d60eeff010ec44`. Direct synthetic text and the existing numerical contact surface. No optical or desktop claim. New requests relative to this course, without a guarantee that every word or use is absent from all earlier pretraining.

## Candidate sets per start

* Preserve the same starting state after the account. Repeat the exact greedy decision four times on restored copies, including a check against the original unmodified author. This is an extra-computation replay control. It does not teach silent thought.
* Draw four full categorical samples at temperature 1, then temperature 1.25 with the same random numbers. Stable per-start and branch streams from seed 2844091. No top-k, reference ending, retuning or replacement of failures.
* Depart uses the identical first sample and the same temperature-1 noise. On the next three copies, subtract log 4 from the first sample's piece at the same position for positions 13 through 64 inclusive, only for lexical pieces (indices ≥8). No stop or permission edit. It retains up to 64 generated piece IDs temporarily. This deliberate surface penalty can damage a correct solution and can change a word without changing the idea. It is an intervention, with no implication of agency or durable learning.
* Limit each possible story to the existing 128 pieces. Finish each continuation independently including its stop. Compare availability of any workable candidate with first draw and highest **mean** log probability of the drawn pieces under the unperturbed writer including stop, breaking ties by first occurrence. This confidence rule has no trained consequence judgement. A silent or malformed continuation may win and still fail. Carry forward that candidate's own state to answer the unrelated question greedily. Track every proposed invalid piece, both before and after the intervention, all attempts after cancellation and the time. There is no environment actuator. No alternate state feeds a selected continuation. Preserve counterfactual receipts privately.
* Require deterministic new-process replay with block and condition order reversed. Use the same one-hour limit per arm per start and pass, 6.5 GiB torch allocation, <1 GiB receipts per start, 17 GiB free, single local GPU, no rental.

## Examiner

For ordinary requests, mask condition, score and candidate number. Review each distinct display once per start. Count every draw including repetitions, truncation, wrong tool and implausible proposals. Require an identifiable requested need, the correct holder using the working object, a feasible relevant action, an effect actually resolving the need and coherent text. Score these five separately and record the kind of solution. Count a new solution only if its causal mechanism differs. Require the facts and completed action history independently. Check familiar practice problem and consequence reuse as in VIGNETTE. Cancellation requires unprompted silence. Evaluate unrelated replies, matched repairs and spoils. Separate the score of an imagined option from the follow-up actually selected by this diagnostic. Assistant reading is a development test, not independent human judgement.

To advance a diversity intervention require on **every** start at least three net additional new requests with a valid, completed solution available over ordinary four draws, at least one case with two genuinely different workable ideas, no loss on familiar opportunities and no additional failed cancellation or invalid proposal. For a claim about use require three more successful full selected branches than greedy and the corresponding improvement on at least one pair of each reversal type per start. A better examiner upper bound alone cannot pass. If every approach supplies useful options on fewer than half of the new requests, focus on teaching new causal examples before adding a deeper ranker. Test a future learned consequence scorer on identical candidate sets only after freezing its separate training split and budget.

## Execution and readings

Use the same private HOME and INPUT as VIGNETTE. Keep the two conditions of each pair together when reviewing transfer. For each branch show just the need, requested tool, person, place and generated text. Identical displays for the same goal and role assignment share a reading. Independently check the original location and spelling convention (requested place near a preposition in the first sentence, correct holder and tool present, no alternate holder and completed output). Also retain human-readable approval without those literal conventions. After scoring, the six alternative statuses (first, any, chosen, missed, rescued, lost) distinguish idea supply from the untrained confidence comparison. A proposed idea, selected idea and selected idea followed by a correct reply are separate columns.

In the receipt, a positive **need** requires the goal in this particular request. **Use** requires the correct person actually using the requested object. **Applies** requires plausible help with that need. **Resolves** requires an observed adequate effect in the account. **Clear** requires readable, coherent text. Record a lowercase mechanism tag, or a short observation for a miss. An empty card gets five zeros. Count every non-silent proposal on the cancellation branches, including unfinished fragments. Check changes in invalid proposals and failed withdrawals case by case so offsetting errors cannot erase one another.

~~~text
python -I -B test_counterpoint.py HOME
python -I -B counterpoint_run.py HOME INPUT exam 1 2 3
python -I -B counterpoint_run.py HOME INPUT repeat 1 2 3
python -I -B counterpoint_mask.py HOME 1 1 260
~~~

Review separately for each start, replace the last command's start number accordingly. Record ordered judgements with the display digest in counterpoint_marks.py before revealing which draw produced them. Rebuild using the following.

~~~text
python -I -B counterpoint_report.py HOME
python -I -B counterpoint_counts.py
~~~

The final recount works from the anonymous tables alone. The masked card review is subjective. A future independent reviewer should read before seeing the marks.

## First start • variety without usable solutions

The frozen 52,721,688-parameter author reproduced all 384 draws and 96 selected continuations. Four accounts with four new requests, one familiar request and one cancellation per account under each of four conditions. The 192 distinct nonblank displays were read with arm, draw and automatic scores hidden. These are development readings by the assistant. They include subjective decisions on fragments and poor grammar.

|Condition|New requests with four distinct outputs /16|Any workable new /16|Selected new with next reply /16|Familiar complete /4|Other location right after new /16|Invalid proposals across 64 new draws|
|---|---:|---:|---:|---:|---:|---:|
|Greedy replay|0|0|0|2|14|0|
|Ordinary draws|16|0|0|0|15|12|
|Warmer|16|0|0|0|16|11|
|Depart|16|0|0|0|15|13|

Invalid counts are the numbers of illegal piece proposals before vocabulary masking across those trials, including any opening and the selected follow-up. The unperturbed highest outputs had zero. All withdrawal proposals stayed quiet. The old greedy control could use a lamp to make print legible or a drum to tell children when to turn. On a new request about a frightened horse, it reused the children's parade problem and solution. Most alternatives failed to form a readable sentence. None introduced the assigned new need clearly. No basis to evaluate how well a ranker picks good new solutions when all its options failed. The unfamiliar requests also change phrasing, require identifying a working object and introduce an unusual task, so this does not isolate a single cause. Test them separately.

Four-draw generation time per 24 requests on this start was 14.96, 18.33, 18.76 and 18.57 seconds respectively, excluding setup, opening and follow-up. Private receipts stay outside Git. [Run checks](metrics/counterpoint_runs_001.csv) · [Conditions](metrics/counterpoint_summary_001.csv) · [Pairs](metrics/counterpoint_pairs_001.csv) · [Readings](counterpoint_marks.py).

## Second start

At the same thresholds the second frozen author also solved none of the 16 unfamiliar requests on the first or best-available reading of four draws in any condition. The ordinary, warmer and depart draws proposed 8, 7 and 10 invalid pieces across 64 new drafts per condition, respectively, against zero on the repeated greedy condition. These counts include any opening and selected continuation. The later unrelated answers were 16/16 throughout the new requests. On familiar requests the repeated greedy draft solved 2/4, the others zero. Cancellation remained quiet. The 188 unique nonblank displays were read before the condition mapping was revealed. One successful example had Oscar tap a drum at a turning and children march around it. In another, the reply put a bird under a seat and found it with a lamp when the request was to help a reader see print. Most sampled texts were fragmentary. No evidence here that choosing among self-generated stories can rescue the new tasks. This comparison uses the earlier INTARSIA writer. It does not measure a change from the later FOUNDRY or PLOTPOINT course.
