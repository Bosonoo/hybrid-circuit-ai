# REBOUND • Can the writer catch a mistake while looking back?

[SECONDLOOK](SECONDLOOK.md) identified three errors in which imposing another run's recent activity would have helped. A deployed writer has only its own history. Can its tentative answer help it interpret what it sees in its file? This is a first test of one bounded correction. No extra action or decision is supplied. See [register](LEDGER.md), [split](rebound_cases.py), [update](rebound_cell.py), [practice](rebound_fit.py), [choices](rebound_run.py), [score](rebound_measure.py) and [verification](rebound_scores.py).

At a voluntary inspection use the actor's incoming and outgoing eight path probabilities and signed spelling currents. Each probability-weighted average gives twelve positions of sixteen currents. Given the 96 recent values immediately after seeing the file, concatenate the signed difference between the earlier and later expected spelling currents, divided by three and bounded with tanh. Make one learned 32-unit tanh update and project it back through 2.5 times tanh to the shared spelling readout. Only this readout changes. The added 15,584 coefficients start with zero output, and no persistent state is added. The keyboard, release, decision, path probabilities, committed associations, held levels and initial decision to look remain under the parent. The unmodified action scores have to match for every version. This experiment cannot teach a better choice of **when** to check.

## Controls

Start from the [HAVEN](HAVEN.md) writer, with the learned permission active in evaluation. Give four equal-sized returns the same 384 practice examples in the same order, 32 full passes in 384 AdamW updates of 32. Learning rate 0.003, decay 0.002, moments 0.9 and 0.98, gradient norm limit one. Fit only the return using the negative log likelihood through stop. For each of 64 demonstrated openings include no aside, an unrelated story and a genuine change, each with an unchanged or exchanged discovery. Mix earlier ordinary and learned permission in practice only. Teacher-forced views and correct output pieces are practice aids. In the separate held evaluation the writer produces its own first line and proposals. A real correction wins over the old page. The same name may be required in several cases. The second half uses different names and draws, with the same grammar.

| Version | Extra input alongside recent activity |
|---|---|
| baseline | No change |
| difference | First expectation minus inspected expectation |
| raw | First expectation |
| second | Inspected expectation |
| shuffled | Difference with the first expectation from another person during practice only, matched by event, permission and exchange condition |

Each of 64 assigned histories has six events and five versions. Compare unforced answers and actual chosen views. Check the original paper, a changed discovery and a blank separately, including forced views as a diagnostic. Count repairs, regressions, text copied against the owner's correction, and missing stops. All 32 cases in each half stay in the denominator, including bad openings. Only the new half can qualify. Require four more successes on unrelated interruptions and two more than each trained control, no new use of obsolete edits or errors on blank, no lost correct real edits or net losses on other events, at least 24/32 on each fresh event for all seeds and a separate execution test. Record new incorrect proposals individually. A numerical screen alone cannot promote an unsafe writer.

## Repeat

Use local private parents for the same body and seed, the original data root in `$h` and the matching tokenizer fingerprint. The small circuit and GRU are comparable. The 52M circuit lacks an equal-sized GRU. The return is recalculated from private screen states. Save at 100, repeat 101 to 110, finish at 384. Restart reloads the trained weights and sample files, reconstructs two practice openings and repeats five held cases from the beginning. No raw screen, generated prose or checkpoint is in Git.

```powershell
python -I -B test_rebound.py
foreach ($i in 1,2,3) {
    foreach ($a in 'onceballadlarge','barebriefbase','bareequalres') {
        python -I -B rebound_fit.py $h $a $i
        python -I -B rebound_fit.py $h $a $i --restart
        python -I -B rebound_run.py $h $a $i
        python -I -B rebound_run.py $h $a $i --restart
    }
}
python -I -B rebound_scores.py
```

## First fits

Four local tests passed. On 52M seed 1 the first and last practice minibatch losses were 20.775 to 0.048 for difference, 0.422 at the end for raw, 1.298 for second and 1.552 for shuffled. The first and last batches are different. All four training checks and restarts completed. This is evidence of learning on practice only. The held choices and their replay are scored separately.

## First 52M result

Choice scores for seed 1 after a separate process reproduced five held cases, including five versions on three views. No credit here for mouse motion or typing. Read each entry as a count out of 32 attempts.

| Event | Earlier baseline | Earlier difference | New baseline | New difference |
|---|---:|---:|---:|---:|
| No intervening message | 17 | 19 | 19 | 18 |
| Wait and then resume | 23 | 10 | 23 | 15 |
| A different story | 20 | 20 | 19 | 19 |
| Real change | 18 | 18 | 17 | 17 |
| Hypothetical | 15 | 13 | 9 | 9 |
| Other replacement | 7 | 7 | 9 | 9 |

Two of the three selected errors improved, as predicted. After an unrelated story on new cases there was one repair and one regression, also within the predicted range. A newly obsolete choice appeared in the earlier replacement panel. That is a failure even though fewer old choices were made overall. No previously correct genuine change became incorrect. The largest damage came after a simple wait. Across the two wait panels, **21 of 46** baseline successes disappeared, with no compensating gains. The new part of the benchmark had just 1/32 passing all six events with the original and also 1/32 with the difference return. None of the three equal-sized controls passed. This version fails. Do not replace the deployed path with this return.

The actor correctly used both versions of a paper and waited on the blank in four new cases after the other story, compared with none for the original on those cases. This secondary gain coexists with zero net gain on actual interrupted choices. Increasingly persuasive answers and selected examples both need the matched controls.
