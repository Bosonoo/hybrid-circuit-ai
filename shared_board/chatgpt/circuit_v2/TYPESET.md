# Can it type its own decisions and then read the paper?

Everything on this page was done in an in-memory test window. There is no path to an operating system. A high score here makes no claim about arbitrary fonts, launching an editor, planning a story or editing it safely.

## TYPESET

Seed-matched HALO bodies and DRAFT 448 × 8 lexical circuits form a 24,454,980-parameter test. The local weights and their hashes come from `v2halo{seed}/deploy.pt` and `v2workspacepaper/draftwide{seed}.f32`. They were trained separately. No optimiser ran on this connection. On these visits one numerical transition carries the HALO voltages, mutable links, sensor history and held contacts together with the 8 lexical layers and a pending piece, position, confirmation and surface flags. HALO's text writes are masked. Only the lexical layers decide on an answer. No evidence yet of transfer into HALO's earlier language memory.

On the marked form the first 96 fixed cells use direct visual comparison with two practice glyph atlases. They include a printed terminator. Bright and dark themes share the same optical rule. This assumes a known grid with a visible caret and designated sender marker. There is no system OCR or input text port. The model internally encodes all its visual choices at once with the training byte codec. It can occupy more than one numerical language step in a single simulator tick. No 20 ms timing claim. Input clipping, an unknown face or a changed line layout may cause a fault or a wrong reading. A pattern in the owner position is not an authenticated sender.

One selected piece drives the key path, one glyph shape at a time. The CFB cascade continues stepping, and layer 4 and the learned key path determine physical key levels. We used the original US keyboard, release hysteresis, veto and visible echo. To advance, the model needs both the applied key-down edge and the new visible glyph at the opposite insertion phase. The environment can suppress or release inputs. It never supplies an answer or a key choice. The printed request is limited to 95 characters. Stop at a non-printable piece, 48 completed pieces or the 260-tick evaluation limit. No newline, real focus change, backspacing, editor launch, authentic owner window or desktop test. The previous version of the page and all text expected by the evaluator stay outside the policy. Replaying ten full ticks after a tensor-only checkpoint at tick 7 gave zero maximum drift including discrete actions.

| Test on the 64 clean requests per fit | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| All pixels read as intended | 64 | 64 | 64 |
| Typed exactly the circuit's direct answer | 64 | 64 | 64 |
| That answer satisfied the request | 63 | 52 | 57 |
| Printable applied edges | 1048 | 1053 | 1051 |
| Finished after the first application lost an edge | 0 | 0 | 0 |
| Finished after the same loss with R | 64 | 64 | 64 |
| Additional edges with R, one per loss | 64 | 64 | 64 |

Same prompts across fits. The first 8 are included in the 64. Swapping just the printed request redirected the responses. Two marked-stale frames preserved every direct answer. No key, click, wheel or movement on the wrong surface, missing owner mark or disconnected glyph path. All three fits matched the direct sequence in 8/8 separate three-turn histories and ended in the right place. Zero stuck inputs in these conditions. Earlier tests on unseen fonts and permission are separate and failures remain.

R is a hand-designed bounded retry after twelve fresh unchanged observations, once only. At two or eight frames of unannounced application delay all 64 answers per seed remained exact. A permanently missing effect made two attempts and stopped. A visibly incorrect first glyph made one attempt and stopped. On the 16-frame stress **all eight per seed duplicated the attempted input**. The application-side effect had already been accepted. A timeout is insufficient to prove that the first input was lost. Keep automatic retry disabled on an unfamiliar surface.

## LEAF-NOTE

The ledger entry labelled V2LEAF at 09:35 UTC refers here to LEAF-NOTE. The earlier display study in [LEAF.md](LEAF.md) remains separate. A fresh 32 pairs of short phrases, each differing only in colour, test whether electrical responses depend on a visible record of prior physical actions. First the circuit is asked to repeat a phrase. The application stores only the printable effects of its own physical key events. Then it is asked to repeat another phrase. We branch all of the resulting state and re-show the adjacent paper, exchange it with its twin, or hide it, with the same printed question. A fourth condition starts with a blank document and a fresh circuit. The exchange modifies only document pixels. The study gives a fresh field at each turn. It does not ask the model to find the document. The model receives no string or previous conversation provided by the host.

The two held questions ask for a full copy or just the colour. In this toy layout a known reading order puts the request before the paper. Those inputs are adjacent in the circuit. There is no secure distinction between arbitrary commands in a document and an owner request. We use only synthetic phrases with no commands in the document. In a real editor this would be unsafe. Before generalising, separate the sender and document visually and train and test conflicting contents. We keep the answers here distinct from both an independently written sentence and a model-initiated decision to take notes.

[Visits](metrics/leaf_visits.csv) count both branches for each shared starting state. `pair` scores both responses against intended contents. `faithful` checks them against actual writing even if the circuit wrote the wrong phrase. `end` additionally requires both original notes and the intervening turn to succeed. `blank` counts the original answer when there was no visible paper. [Stages](metrics/leaf_stages.csv) also give the cold control. Each pair is reused in the reverse direction so cases are dependent.

## Reproduce

Start here with the matching private weights and test packets from [BOOKS.md](BOOKS.md), [typing runs](metrics/typeset_runs.csv) and [conditions](metrics/typeset.csv). Use fresh output names in a clean private run root. No numeric result depends on reusing a directory. The first coding attempt stopped at an attribute name collision before the first rendered page. The corrected method is `typeset_cells`.

```powershell
foreach ($s in 1,2,3) {
  python -I -B -u typeset_trial.py --seed $s --name "v2typesetb$s"
  python -I -B -u typeset_trial.py --seed $s --name "v2typesetecho$s" --n 64
  python -I -B -u typeset_trial.py --seed $s --name "v2typesetplan$s" --group resume
  python -I -B -u typeset_trial.py --seed $s --name "v2typesetr$s" --retry
  python -I -B -u typeset_trial.py --seed $s --name "v2typesetrfull$s" --retry --n 64 --modes clean delay drop wrong missing swap cut lag2 lag8 persistent wrongletter
  foreach ($k in "draft","form") {
    if ($s -eq 1) { python -I -B -u leaf_trial.py --seed $s --lex $k --name "v2leaf${k}tiny$s" }
    python -I -B -u leaf_trial.py --seed $s --lex $k --n 64 --name "v2leaf${k}full$s"
  }
}
python -I -B -u typeset_scores.py
python -I -B -u leaf_note_scores.py
```
