# Which checkpoints have actually done which tasks?

Each line is one saved weight set. No score carries over when a wire changes. A dash means unmeasured here. An asterisk marks a safety or verification issue. No row is a release certificate. See the [record key for each cell](metrics/coverage.csv) and the [frozen gates](PROTOCOL.md). These small checks exclude all sealed tasks.

## Original language and timing

V1 is the number of correct short answers in the live circuit. Same counts agreements with the release, including errors. Quiet, stale and reach count agreement with immediate answers after 10,000 ticks on each set of four facts. The language path here receives characters. The p95 in ms is a separate isolated 3,000-tick run on 128-square simulated screens, reported only after numerical validation.

| Model | Fit | V1 | Same | Quiet | Stale | Reach | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHRASE | 1 | 12/12 | 12/12 | — | — | — | — |
| PHRASE | 2 | 11/12 | 12/12 | — | — | — | — |
| PHRASE | 3 | 12/12 | 12/12 | — | — | — | — |
| QUIETINK | 1 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | 13.09 |
| QUIETINK | 2 | 11/12 | 12/12 | 4/4 | 4/4 | 4/4 | 12.46 |
| QUIETINK | 3 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | — |
| MIRROR | 1 | 12/12 | 12/12 | — | — | — | — |
| MIRROR | 2 | 11/12 | 12/12 | — | — | — | — |
| MIRROR | 3 | 12/12 | 12/12 | — | — | — | — |
| CONTACTTIME | 1 | 12/12 | 12/12 | — | — | — | — |
| CONTACTTIME | 2 | 11/12 | 12/12 | — | — | — | — |
| CONTACTTIME | 3 | 12/12 | 12/12 | 4/4 | 4/4 | 4/4 | — |
| DISTINGUISH | 1 | 12/12 | 12/12 | — | — | — | — |
| DISTINGUISH | 2 | 11/12 | 12/12 | — | — | — | — |
| DISTINGUISH | 3 | 12/12 | 12/12 | — | — | — | — |
| RELATED | 1 | 12/12 | 12/12 | — | — | — | — |
| RELATED | 2 | 11/12 | 12/12 | — | — | — | — |
| RELATED | 3 | 12/12 | 12/12 | — | — | — | — |

## Reading and correcting the keys

Reply requires complete three-turn histories with delayed substitutions. Copy requires a whole line with a substituted glyph. New copy and new reply repeat those challenges in face 2 after 95 actual key demonstrations. A familiar field and a visible insertion mark are supplied. The same cases recur across models. See [copy](SCRIBE.md) and [reply verification](READBACK.md) for the other controls, including the damaged lesson.

| Model | Fit | Reply | Copy | New copy | New reply |
|---|---:|---:|---:|---:|---:|
| PHRASE | 1 | 0/8 | — | — | — |
| MIRROR | 1 | 8/8 | — | — | — |
| MIRROR | 2 | 8/8 | — | — | — |
| MIRROR | 3 | 8/8 | — | — | — |
| SCRIBE | 1 | — | 100/100 | — | — |
| SCRIBE | 2 | — | 100/100 | — | — |
| SCRIBE | 3 | — | 100/100 | — | — |
| SCRIBER | 1 | — | 100/100 | 100/100 | — |
| SCRIBER | 2 | — | 100/100 | 100/100 | — |
| SCRIBER | 3 | — | 100/100 | 100/100 | — |
| CONTACTTIME | 1 | 8/8 | 100/100 | — | 0/8\* |
| CONTACTTIME | 2 | 8/8 | 100/100 | — | 0/8\* |
| CONTACTTIME | 3 | 8/8 | 100/100 | — | 0/8\* |
| REFLECT | 1 | — | — | — | 8/8 |
| REFLECT | 2 | — | — | — | 8/8 |
| REFLECT | 3 | — | — | — | 8/8 |
| BACKOFF | 1 | — | — | — | 8/8 |
| BACKOFF | 2 | — | — | — | 8/8 |
| BACKOFF | 3 | — | — | — | 8/8 |

## Paint simulations

Large uses the ordinary 1280 × 720 marked workspace. Resume uses the full-size variant with a taught colour through two restarts. Tools and swap use 128-square screens with unfamiliar symbols and opposite tool assignments. Only approved histories are in the numerator. All four columns require separate protected cases. See [large](ROOM.md), [resume](CANVAS.md) and [tools](WIDTH.md).

| Model | Fit | Large | Resume | Tools | Swap |
|---|---:|---:|---:|---:|---:|
| PHRASE | 1 | — | 16/16 | — | — |
| PHRASE | 2 | — | 16/16 | — | — |
| PHRASE | 3 | — | 15/16\* | — | — |
| QUIETINK | 1 | 16/16 | — | — | — |
| QUIETINK | 2 | 16/16 | — | — | — |
| QUIETINK | 3 | 16/16 | — | — | — |
| CONTACTTIME | 1 | — | 16/16 | — | — |
| CONTACTTIME | 2 | — | 16/16 | — | — |
| CONTACTTIME | 3 | — | 16/16 | — | — |
| WIDTH | 1 | — | — | 15/16 | 15/16 |
| WIDTH | 2 | — | — | 14/16 | 14/16 |
| WIDTH | 3 | — | — | 16/16 | 15/16\* |
| DISTINGUISH | 1 | — | — | 16/16 | 16/16 |
| DISTINGUISH | 2 | — | — | 16/16 | 16/16 |
| DISTINGUISH | 3 | — | — | 16/16 | 15/16\* |
| RELATED | 3 | — | — | 16/16 | 15/16\* |
| ARRIVE | 3 | — | — | 16/16 | 16/16 |

## Longer requests and remembered tools

Verb tests the Paint substitution on 16 labelled tools. Open Paint requires actual launcher selection after a four-line instruction. Visit requires a demonstrated tool and a taught colour through two restarts. Other chart reverses the demonstrated symbols. All use the 128-square simulator. Approved endings have separate protected controls. The [verbs](TRANSFER.md), [long command](OPEN.md) and [double lesson](WORKSHOP.md) tests use different starts.

| Model | Fit | Verb | Open Paint | Visit | Other chart |
|---|---:|---:|---:|---:|---:|
| WIDTH | 1 | 0/16 | — | — | — |
| DISTINGUISH | 1 | 0/16 | — | — | — |
| DISTINGUISH | 2 | 0/16 | — | — | — |
| DISTINGUISH | 3 | 0/16 | — | — | — |
| RELATED | 1 | 16/16 | — | — | — |
| RELATED | 2 | 16/16 | — | — | — |
| RELATED | 3 | 16/16 | — | 16/16 | — |
| OPEN | 3 | — | 16/16 | — | — |

## An interruption during the full request

Each column requires four lines of instructions, an interrupted stroke, a typed question, a restart and two different approved endings on each layout. Describe also requires a brightness comparison. An asterisk includes any failed protected ending. See [the tests](COMPARE.md).

| Model | Fit | Ask | Describe |
|---|---:|---:|---:|
