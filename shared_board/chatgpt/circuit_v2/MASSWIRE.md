# MASSWIRE | What changes when the background gets larger?

30 December UTC. This study follows [PAIRWIRE](PAIRWIRE.md). The earlier predictions concerned a loss somewhere, not which history would fail. The following pattern was found **after** looking at all 36 types across the selected widths. It is now the specific target of a mathematical and causal check. No new training.

The five linked fits with every group right at length 96 and six owners each showed exactly one failed type at the first wider sampled size with any miss. A holds the notebook. B and C trade, leaving A with it. A and B then trade. The answer must be B. Every one of the five said A after the first event and C after the second. This is history 19, with site numbers 0,1,2. Tied GRU start two missed three types at six. Keep it as well. These measurements do not show that the model implemented the operations in reverse order.

## Mechanism and tests

Adding identically idle sites changes the mean even when no new participant is involved. A cue history touches at most five sites counting the opening owner. Follow the active roles and just one more site. Every unused role has the same trajectory by induction. With b the background trajectory and p_j the selected site values, the entire shared input on any tick equals

    b + x sum_j(p_j−b),   x = 1/n.

The sum ranges over the distinct named roles. The filter also receives this mass. There is no weight fit. Holding the multiplier fixed for some ticks is an intervention on the shared **calculation**, not a replay of fixed numbers from another run. All private state and all future inputs to the model advance normally. It is an examiner perturbation. No corrective instruction or real-world action is permitted.

1. Sweep the 36 two-event types at every integer width 6..64 for each of the six linked starts. Reproduce all overlapping PAIRWIRE choices and targets before interpreting new widths. Cross-check the reduced computation against explicit extra sites. Report all starts, including any earlier failures that change the interpretation. Test whether 19 is the unique earliest loss above six **among all these integers** on each of the five previously clean starts. Plotting only n=8 and n=12 could have missed something else.
2. For type 19 alone, try to certify the real-arithmetic output for every integer n ≥ 6 at every boundary, including a tail to infinity. Use the fitted binary32 weights as exact rationals, smooth real sigmoid and tanh, and 9/10 in the filter. Use intervals with rational outward bounds for the nonlinearities. Compare with a second implementation at higher precision. A successful stronger result requires strict margins over every other site at all certified decisions. Record ties, inconclusive cells, any deterioration of the interval bounds and all changes of winner. The first conjecture is that each of the five has a single permanent transition from B to C. This can fail when adding even more inactive sites. It is not a certification of every rounding mode, every possible history or a noisy interval. All earlier gates stand.
3. On all six machines compare 6↔12 sites by changing only x over the twelve ticks of each history. Cover all 4,096 patterns. Bit zero selects six sites on the first tick, bit eleven on the last. An unset bit selects twelve. The two endpoints must reproduce the observations. Also examine the first affected integer above six for history 19 per fit. If this history already fails at six, flag the baseline and use 12 only. Report all minimal repairs for the selected example, damage on previously correct histories and the converse intervention. Summarize all twelve ticks, including timing-irrelevant ones. Keep every history, including ineffective exchanges. Proposals of new special behavior or a change to deployed devices are outside this diagnosis.
4. For the five references predict that using six only on the first eight ticks (opening and first event) will repair type 19 at twelve on at least three of them, whereas changing only the final four will not do so on all five. Include the complementary masks, the eight assignments that change the width only between the opening, first exchange and second exchange, and additional analyses if marked retrospective. Compare altered answers and repairs and losses. Estimate changes on the full set of 36. A successful intervention gives causal evidence for a pathway in this implementation, without showing a unique representation.

Single-threaded CPU. No new data, hardware access or rental. Use the exact PAIRWIRE refits outside Git. Keep 17 GiB free and use at most 128 MiB of additional scratch space. Allow two hours per traversal of each empirical test and three hours per direction for the interval checks. Keep failed expectations. Only claim a result for a region if the bounds close. Software corrections, changed verification methods and any follow-up experiments will be recorded separately.

## Results • 30 December UTC

[Width table](metrics/pairwire_mass_scan_grade_001.csv) · [Reduced and explicit checks](metrics/pairwire_mass_scan_001.csv) · [Interval results](metrics/pairwire_mass_theorem_001.csv) · [All timing comparisons](metrics/pairwire_mass_timing_001.csv)

On the previously successful five fits, every intermediate integer check upheld the pattern. Exactly one history type failed at the first affected width, out of 36. The earliest failures occurred at **9 / 8 / 11** sites for the electrical fits and **8 / 10** for the first and third tied GRU. The second GRU already failed three histories at six. The five clean fits kept the correct first answer A at the first affected width, then answered C instead of B. The first decision can eventually become a tie between B and C even though neither should have the notebook at that time.

### Where the answer changes

For this one history, using the stored binary32 coefficients as exact reals, h updated with 9/10 and the real-valued nonlinearities, the following covers **every integer n ≥ 6**. It concerns the specific parameters and contact schedule, with no channel noise. A tie here means two equally strong sites at the top. Each row starts with an A on the opening signal.

| Layout | Start | Correct through n | First trade | Second trade after last correct n |
|---|---:|---:|---|---|
| Electrical | 1 | 8 | A always | C from 9 |
| Electrical | 2 | 7 | A to 19, tie from 20 | C from 8 |
| Electrical | 3 | 10 | A always | C from 11 |
| Tied GRU | 1 | 7 | A to 10, tie from 11 | C from 8 |
| Tied GRU | 2 | 8 | A always | A from 9 to 39, C from 40 |
| Tied GRU | 3 | 9 | A to 23, tie from 24 | C from 10 |

For the [integer checks](masswire_bound.py), represent an interval as two signed integers divided by 2^160. Each stored weight converts exactly. Linear operations enclose each sum with signs accounted for. Products use all four corners, and the convex rate update uses its monotonicity in both the old and proposed levels. To evaluate sigmoid at a scaled endpoint, use symmetry for negative arguments. Above 160 the elementary bound exp(160)>2^160 suffices. For smaller positive arguments divide by 2^k to at most one half. Evaluate 32 positive Taylor terms of exp in addition to the constant, rounding each endpoint outward. All omitted terms total at most twice the next. Square k times and use monotonicity of t/(1+t). The other nonlinearity is twice sigmoid of twice its input minus one.

Keep A,B,C and one inactive site's trajectory. At each step the mean is x(A+B+C)+(1−3x)background. Each coefficient is nonnegative. Substitute the endpoints of all four voltages and the two endpoints of x. Repeatedly enclosing x more loosely than the true common parameter is safe. Group symmetry gives equality of B and C during the first trade. At each check compare a leading group's lower score to every other group's upper score with the original 0.000001 scaled tolerance. A winning group of equal copies counts as a tie. A range closes only when the group wins strictly. [Individual bounds](metrics/pairwire_mass_bounds_1_001.csv) give the three lower gaps multiplied by 10^10 and rounded down. Code x denotes a tie, u an unresolved comparison. End zero means no finite upper endpoint for n.

[Verification](masswire_certify.py) checks widths 6 through 64 once per model, includes a separate point at 96, and bisects ranges in reciprocal size from 65 to the limit. In all, 360 individual and 40 retained range certificates, with no open results. There were 74 attempted range checks. A separate implementation using 78-digit decimal arithmetic checked all individual points plus selected range endpoints, including zero reciprocal, against the enclosures. The mathematical argument rests on outward integer operations and the fixed parameter digests. The check is not a verification of compiler-specific floating-point operations at every size. [Certificate counts](metrics/pairwire_mass_proof_001.csv).

### Which ticks mattered?

We changed how strongly the same local contributors influence the running average on arbitrary subsets of the twelve updates. The decisions used the usual unmodified readout. At twelve sites, changing just the opening and first trade to the six-site coefficient restored every step on the selected history in all five previously clean fits, changing only the final trade did so in two. If grading only the very last answer, that last count would be three. Both whole-period predictions held.

After inspecting individual ticks we found an even smaller intervention. **Only at tick 5**, using tick 0 for the opening, compute the mean with x=1/6 instead of x=1/n. This is the second illuminated tick of the first exchange. At the first affected size it closed the one gap and all 36 histories passed on each of the five. The converse intervention at this tick spoiled the chosen history on all five. At twelve sites the intervention still restored the selected case on all five, and changed complete counts across the 36 cases from 35/34/35 to 36/36/36 for the electrical models and 21/35 to 28/36 on the two previously clean GRUs. On tied GRU start 2, 22 remained 22 and the selected error remained. Earlier, at nine sites, it lost another case. No intervention is supplied to the autonomous learner. The observation concerns a change in the effective population contribution. There is no unique clock identified for all learning runs. [New test](MIDWIRE.md).

Check [all twelve ticks](metrics/pairwire_mass_ticks_001.csv), [whole periods](metrics/pairwire_mass_periods_001.csv) and [smallest changes](metrics/pairwire_mass_edits_001.csv). In the edits table, mask means the final pattern of using six. Edits records the changes relative to the starting mask. Timing comparisons use the full case including the first answer. Count and ending give successful masks out of 4,096 on the selected case with or without earlier decisions. The earlier eight and later four columns are opening_first and later. In ticks, plus19 and minus19 are changes among 2,048 paired choices of all other ticks. The three [first](metrics/pairwire_mass_gates_1_001.csv), [second](metrics/pairwire_mass_gates_2_001.csv) and [third](metrics/pairwire_mass_gates_3_001.csv) start files contain the full choices by increasing mask. Earlier decisions repeat every 16 and 256 masks respectively and are stored once. Characters a through f are site indices in order. The scan margins use 10^8 times the scaled output difference.

### Verification

Use the same external directory WORK and environment as the [reproduced model](PAIRWIRE.md). Standard Python suffices for the last two commands. The earlier ones use the six public refits. The two traversal orders matched. Width and time tests took 54.174 and 54.740 seconds. Interval verification took 63.547 and 65.252 seconds. No cost beyond local hardware. Nine unit tests include interval arithmetic and evidence checks.

    python -I -B masswire_stress.py WORK
    python -I -B masswire_stress.py WORK --reverse
    python -I -B masswire_certify.py WORK
    python -I -B masswire_certify.py WORK --reverse
    python -I -B masswire_grade.py
    python -I -B test_masswire.py Repeat in reverse in a fresh process.
