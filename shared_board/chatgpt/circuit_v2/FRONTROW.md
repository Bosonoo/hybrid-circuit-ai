# FRONTROW • one simulated visit from reading to submission

**Start 1 completed 4/12 visits.** The [registered minimum](PROSCENIUM.md#gates) was 10/12. Only one of the six pairs succeeded on both visits. This page collects the original FRONTROW evidence from 29 December 2026 UTC. The numerical results are from that earlier development run. No new writer was fitted or run for this page.

## What the model did

The [52,775,357-parameter package](metrics/frontrow_models_001.csv) was the Returning Joint author after 2,560 updates. It received synthetic screen frames and used a simulated pointer to operate a visible keyboard. The [runner](frontrow_run.py) carried the writer and desk through a sequence of messages. It saved the first attempted typing contact in each visit for a separate replay. The [turn code](reed_run.py) includes the controlled glyph reader, keyboard layout and simulated hand. This result applies to that display and its calibration. It gives no score for a live desktop, arbitrary fonts or free-form dialogue.

Each pair used the same account with two different destination questions. Tasks also required quiet reading, respecting a withdrawn story request, answering a new story request and identifying another person's place. [PROSCENIUM](PROSCENIUM.md) defines the cases, earlier course, masked story judgements, controls and gates.

| Observation on the same twelve visits | Recorded outcome |
|---|---:|
| Messages read exactly | 88/88 |
| Required quiet turns, including 12 withdrawals | 52/52 |
| Presses applied / attempted | 2,971/2,971 |
| Submissions | 36 |
| Turns matching the separate language output and state | 88/88 |
| Visits with a recorded restart | 12/12 |
| Correct destination replies | 6/12 |
| Stories passing the existing review | 8/12 |
| Correct final place replies | 12/12 |
| Complete visits | 4/12 |

There were 110,186 simulated ticks. The [turn table](metrics/frontrow_lines_001.csv) has 78 applied contacts on destination replies, 2,785 on stories and 108 on place replies. The [gate table](metrics/frontrow_gates_001.csv) records no wrong contact, held exit or timeout. Its clean device check passed. Its complete-visit and integrated checks both failed.

## Where the visit failed

The [visit table](metrics/frontrow_visits_001.csv) gives four successes on both story and route, four on story alone, two on route alone and two on neither. The first recorded failure on all eight unsuccessful visits was `spelling`. In [the scorer](frontrow_counts.py) that category includes a nonempty reply that fails the language grade, including a failed story. It does not identify a particular misspelled word. The [reporter](frontrow_report.py) separately checks agreement with a direct text run. On these visits the model delivered the same errors through the keyboard.

Two later comparisons reuse the same twelve histories. [GANGWAY](GANGWAY.md) gave 12 route replies, six passing stories and [six complete visits](metrics/gangway_gates_001.csv). [INTERMISSION](INTERMISSION.md) gave 12 route replies, eight passing stories and [eight complete visits](metrics/intermissiondesk_gates_001.csv). These three rows of evidence share tasks and a starting author. They cannot be combined into three independent starts.

## Check the records

From this project directory, run `python -I -B frontrow_counts.py`. It reconstructs visits and gates from the [model](metrics/frontrow_models_001.csv), [attempts](metrics/frontrow_attempts_001.csv), [turns](metrics/frontrow_lines_001.csv) and earlier public scores. A successful recount checks the tables. To reproduce the original experiment with the required private inputs, use the [full procedure](PROSCENIUM.md#reproduction), including the independent reverse replay and masked review. This snapshot contains only start 1 for FRONTROW.
