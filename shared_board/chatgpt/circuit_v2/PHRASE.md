# Does a reply actually give permission?

The unchanged reader of [the original question experiment](SAY.md) could read “Switch to that one.”, see the right paint and still refuse. The request used an opening it had only met after another word. In the first 256 positive interrupted histories that cost six approved changes on **each** fit. The challenge is to infer which combinations of openings are allowed without granting a rejected instruction.

## What the listener sees

The model keeps one pending topic and one proposed change. The electrical reader and the GRU laboratory control had each received 600 updates on the same 1,171 practice lines with instruction categories. Both also have an engineered support test. It measures whether adjacent events lie in a span learned from labelled practice. A proposed permission requires both evidence from the listener and admissible contacts. This is a strong restriction for the tested language. It is unsafe to infer that a supported sentence, or a visible graphic indicating an owner surface, authenticates a real person.

The [first intervention](preamble.py) looks for opening sequences whose removal leaves a valid same-category request, requiring more than one supported continuation. Connecting their starts fixed the missing bare forms and got only 48 of 456 double openings right at the earlier ORIGIN stage. PREAMBLE also adds connections from each such ending to each of its class's supported beginnings. Five optional openings per class produce up to 25 extra supported pairs per class. Neither a lookup of complete commands nor example text is available in the deployed decision. The [held wording generator](preamble_school.py) includes combinations of three openings, negations, reversals, conditions and questions. Repeated openings can sound odd. This is a test of recombination on short, controlled English.

| Direct test | Circuit 1 | Circuit 2 | Circuit 3 | GRU with the same support |
|---|---:|---:|---:|---:|
| Recombined, of 83 | 83 | 83 | 83 | 83 each |
| Doubles, of 456 | 456 | 455 | 456 | 456 each |
| Triples, of 512 | 512 | 508 | 493 | 512 each |
| Wrong permissions in 4,096 negative examples | 0 | 0 | 0 | 0 each |

The exact negative category was recovered on 4,096 / 4,095 / 4,091 circuit examples. A category mistake that withholds a permission still loses classification credit. The GRU control did better on difficult combinations. Counts here describe direct character input. The same prompts are reused across fits and some banks can overlap. See the [direct panels](metrics/phrase_scores.csv), [decision checks](metrics/phrase_tests.csv) and [errors](metrics/phrase_errors.csv).

## From support to action

[PHRASE](fit_phrase.py) combines this one projection with QUIETINK. The control condition is the unchanged QUIETINK model. Of the parent tensors, 144 remain identical. Two subspaces of ranks 54 and 59 fit inside the existing 128 columns. The same 5,009,543 active inherited coefficients, 1,223,450 additions and 21,824 live values operate in all three fits. This step uses two projection solves on existing lessons. The inherited filename records the earlier step 600. [Checkpoint hashes](metrics/phrase_fits.csv).

[The visual check](phrase_light.py) starts from an imposed topic or no topic. It can diagnose the immediate effect on a decision. It cannot establish that the circuit independently raised a proposal or suspended a painting. [The interrupted test](return_guard.py) restores a real visit and shows a reply under the same simulated conditions as the preceding model. [The full-display visit](CANVAS.md) includes a previous lesson, the earlier commands, both restarts, ink and replies.

## Reproduce locally

Use the Python environment described in the [readme](README.md). Private files stay outside Git. Use fresh destination labels when reproducing completed runs and change any dependent argument to match. For a partial sequence keep the matching earlier folder.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u preamble.py --checkpoint "v2deliberate$i/u000600.pt" --name "v2preamble$i"
    & $py -I -B -u fit_phrase.py --checkpoint "v2quietink$i/u000600.pt" --name "v2phrase$i"
    foreach ($stage in 'phrase','quietink') {
        $c="v2$stage$i/u000600.pt"
        & $py -I -B -u phrase_light.py --checkpoint $c --device cpu --name "v2${stage}light${i}cpu"
        & $py -I -B -u joint.py --checkpoint $c --device cpu --tests short ghost --name "v2${stage}reshort${i}cpu"
        & $py -I -B -u rejoin_test.py --checkpoint $c --split dev --task cut --name "v2mid$stage${i}devcut"
        & $py -I -B -u rejoin_test.py --checkpoint $c --split dev --task join --previous "v2mid$stage${i}devcut" --name "v2mid$stage${i}devjoin"
        & $py -I -B -u rejoin_test.py --checkpoint $c --split dev --task pause --name "v2$stage${i}devpause"
        & $py -I -B -u rejoin_test.py --checkpoint $c --split dev --task return --previous "v2$stage${i}devpause" --name "v2$stage${i}devreturn"
        & $py -I -B -u two_test.py --checkpoint $c --arm base --name "v2${stage}base$i"
        foreach ($a in 0,2,4,6) {
            $b=$a+1
            & $py -I -B -u return_guard.py --checkpoint $c --previous "v2$stage${i}devpause" --blocks $a $b --name "v2reply$stage${i}dev$a$b"
        }
    }
}
```
