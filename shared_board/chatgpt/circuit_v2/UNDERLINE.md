# Should practice show which word to look at?

The question concerns information a reader can extract from the owner's request and the writer's actual page. [DESKBRIEF](DESKBRIEF.md) found job answers were worse with the request in view. Here we hold the 32-row contact, vocabulary and initial parameters constant. We teach a new set of questions about actual and requested details. We test whether a training signal rewarding attention to a word adds anything once that signal disappears. No person's gaze or other recordings are used.

[Registration](LEDGER.md) · [Lessons](underline_cases.py) · [Training and evaluation](underline_run.py) · [Tests](test_underline.py) · [Audit](underline_scores.py) · [Curves](metrics/underline_fit_01.csv) · [Pair scores](metrics/underline_panels_01.csv) · [Actual histories](metrics/underline_transfers_01.csv)

## What varies

Half the challenge is knowing which account can answer. The other half is finding the right word within it. Each of 768 lesson pairs exchanges the people, jobs and objects between matched histories. Some accounts share a style. Some use the language of a request followed by prose. Others let the writer choose a name. A deliberately reversed assignment requires the other pane to provide the name. The denser examples ask for all six answers. Asymmetric examples ask for three roles twice. The test holds out complete questions, source frames and fresh synthetic words. Prior literary training of an embedding does not guarantee every word is new to the writer. Only the reader lessons have that exclusion.

Each new fit gets exactly the same lessons, order and initial state. Four passes with four pairs per update make 768 Adam updates, step size 0.003 and gradient norm cap one. 48 answers per update. The spelling loss fits signed currents through stop. The extra signal is −0.1 times log share at the intended word, averaged over the batch. The correct location is computed by matching the unique spelling of a known training answer. This is a practice-only position label. It never enters a contact update. The scrambled comparison permutes those six positions within each lesson, retaining coincidences including duplicate questions. 2,113 of 9,216 locations coincide per pass. The spelling-only control gives this signal zero weight. A fourth reference uses the frozen DUPLEXR joint fit on its earlier course. The four have the same word budget at inference. Only one is used at a time.

The three independent training seeds are crossed with the original large and small circuit embeddings, the small GRU embedding and the small circuit embedding with a matched GRU reader. A family receives only its own verified language contacts. The base author does no additional writing in this experiment. The first 16 owner words and initial 16 page words are supplied for each history. No voluntary file choice, mouse or delivery credit.

## How to fail

Both new simulated panels require 36/64 complete pairs with ≥80% per role and source. Attention supervision also needs six additional role pairs versus both same-course controls and six additional paper triples over spelling alone. Require every DESKBRIEF absolute and exchange check and at most two ordinary pairs lost versus the frozen reader. Original histories are reused as development data. Count each draw once, never add original histories to their counterfactuals. See the [first diagnostic](LOUPE.md) on how spelling can fail.

## First seed with the large writer embedding

| Reader | Role pairs /64 | Style pairs /64 | Regular /64 | Paper triples /48 | Changed brief /48 | Desk triples /4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier joint | 2 | 0 | 64 | 8 | 2 | 0 |
| Spelling alone | 6 | 1 | 64 | 25 | 20 | 3 |
| Extra location loss | 9 | 2 | 64 | 26 | 23 | 3 |
| Scrambled locations | 0 | 0 | 59 | 18 | 16 | 1 |

Both paper predictions held. Practice helped here. The extra loss added only one paper triple and three role pairs over spelling alone. Guided got 36/48 names, 40 jobs, 38 items and 23/38 complete on eligible alternative pages. The two clean lessons got all four jobs, four items and the three valid names on the physical starts. The fourth name stays a failure. Questions in these small panels share wording. No method passed the generalisation gate.

## Replay

Use the same `$py`, `$h` and family and reader arguments as [DUPLEX](DUPLEX.md). The real tests require the corresponding DESKBRIEF record. The frozen benchmark must agree exactly before comparing transfer.

```powershell
& $py -I -B test_underline.py
foreach ($stage in 'fit','paper','desk') {
  & $py -I -B -u underline_run.py $h onceballadlarge 1 local $stage
  & $py -I -B -u underline_run.py $h onceballadlarge 1 local $stage --restart
}
& $py -I -B underline_scores.py
```
