# Would this sentence actually change the fact?

A new fact can start the same way as an imagined change. We let the word form on temporary connections. When the sentence ends, the circuit can transfer the proposal to longer-lived contacts or preserve the earlier word. The decision has to work on visible evidence available by then. The broader test is whether it can explain the resulting fact with its own speech.

## Decision test

Each panel has 240 six-role cases, eight new names for each combination of role and length from three to seven. Names get reused across paired continuations. A single missed phrase can therefore cost 240 points. The first three panels reuse names. The last has new values. These are direct electrical tests with prepared contacts, synthetic sentences, newline boundaries, a fixed six-role addressing arrangement and previously supervised opening and closing decisions. The decision receives the sign of which outcome helped in training. There is no task answer or separate decision state during evaluation.

The [earlier model](ACCORD.md) used positions in a thirty-one-step trace of 41 currents. [SIFT](sift.py) uses a sum of products between those currents at offsets of one and two. The 3,362 normalised products still distinguish order. A familiar pair can now be recognised elsewhere in the trace. A [ridge fit](fit_sift.py) estimates the sign of the benefit of committing over holding. The penalty is 0.001 in mean-square units. An empty trace retains the previous decision. An active one needs a score above 0.25. No new live state. There are 4,608 training histories including 3,072 active suffix examples. A zero margin, shuffled benefits and the unmodified projection share exactly the same provisional charges.

[SIFT R](sift_recent.py) weights the later element of each product by age with an eight-character half-life. To distinguish the effects of changing practice and the electrical response, [the comparison](fit_recent.py) uses 12,288 active exposures per arm. It crosses original and decaying weights with the original eight endings repeated four times or a mix with 24 more. No held ending in [the test](recent_world.py) occurs verbatim in practice. There is overlap in words. The new set adds held statements from an unfamiliar vocabulary as well as new combinations. The second clause is decisive in this grammar.

## All three fits

These counts require every committed name to be correct. Each cell lists fits 1, 2 and 3, or one result shared by all. [Original detail](metrics/sift_decisions.csv) and [revised detail](metrics/recent_decisions.csv) include each phrase, accepted changes, unwanted changes and the shuffled control.

| Condition | Familiar /2880 | Transfer /1920 | Harder /2880 | Fresh /2880 |
|---|---:|---:|---:|---:|
| Earlier positional projection | 2880 | 1680, 1652, 1200 | 1920, 1680, 1680 | — |
| SIFT | 2880 | 1680 | 2400, 2400, 2160 | 1920, 1920, 1680 |
| Decay alone | 2880 | 1680 | 2640, 2640, 2400 | 2160, 2160, 1920 |
| Wider practice alone | 2880 | 1920, 1680, 1920 | 2640 | 2400, 2640, 2400 |
| SIFT R, both | 2880 | 1920, 1680, 1920 | 2880 | 2640 |
| Shuffled benefit | 1920 | 960 | 1440 | 1440 |

The original lagged fit prevented the 240, 28 and 480 unwanted transfer changes of the previous control. It declined a quarter of the valid requests on that panel. On the harder panel, fit 3 accepted 240 changes described as fiction. Lowering the margin to zero admitted 240 unwanted changes on the fit 3 transfer panel too.

**SIFT R failed.** The combined fit made no prohibited changes in these four panels and left the other roles intact. Yet it declined every “Go ahead.” request and fit 2 declined every “Confirm that.” as well. It met 1,200 of 1,440 required changes on the fresh panel, 83.3% against 90% required. The 91.7% overall accuracy hides this. Both effects contributed on the harder panel. The new vocabulary remains unreliable. No permission to use this component to authorise actions follows from these checks.

The separate [conversation test](sift_test.py) begins from a live empty state and supplies the transcript one character at a time. Its read-only monitor records every transient write including those the final answer could hide. The speaker receives its own previous output. On the [original version](metrics/sift_live.csv), 240, 240 and 238 of 288 delayed replies were correct, with 188, 184 and 113 matching immediate acknowledgements. The six-role test gave all 288 answers on both real and imagined branches on every fit, with no observed interference. This narrower task does not cover the suffix failures. Use [the revised conversation table](metrics/recent_live.csv), [six-role table](metrics/recent_six.csv), [fit checks](metrics/recent_fit.csv) and [first version](metrics/sift_fit.csv) for the separate comparisons. None is a screen score.

## Reproduce

Start from [ACCORD](ACCORD.md) in the [local environment](COMMANDS.md). Use a fresh private directory tree for unchanged names.

```powershell
foreach ($s in 1,2,3) {
    & $py -I -B -u fit_sift.py --checkpoint "v2accord$s/accord_all.pt" --name "v2sift$s"
    & $py -I -B -u fit_recent.py --checkpoint "v2sift$s/sift.pt" --name "v2recent$s"
    foreach ($p in "sift","recent") {
        foreach ($t in "replay","six","live") {
            & $py -I -B -u sift_test.py --checkpoint "v2$p$s/$p.pt" --task $t --name "v2$p$t$s"
        }
    }
}
& $py -I -B -u sift_scores.py
```

## Retaining the right word and saying the right thing

[Revised conversation measurements](metrics/recent_live.csv), six endings for each of 48 histories. Fit order 1, 2 and 3. All three retained 288 of 288 intended spellings with no unauthorised change, and gave all 288 earlier picture and cup answers. Delayed exact speech reached 288, 288 and 286. Immediate confirmations reached only 235, 230 and 113. These numbers refer to the older six-ending set. The new SIGNET conversation uses different names, different endings and a different question. [SHUNT](SHUNT.md) tests whether the timing of the first-layer input can account for unsupported acknowledgements.
