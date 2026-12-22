# When the writer looks back

**In the simulator it sometimes chooses Files, reads its own earlier line and changes the next line accordingly.** A request to continue the story need not mention opening the file. That demonstrates a useful behaviour. Whether it can reliably decide to look because it has forgotten something is a harder question.

All cells with slashes give counts for **seed 1 / seed 2 / seed 3**. A dash marks a missing comparison. The three writers had different parents, data and checkpoints across these studies. Do not join their skills into one product or add repeated cases as independent evidence. The small GRU is a comparison with a similar small parent. There is no parameter-matched large GRU. Every recorded mouse movement and key event here occurred in a simulator.

## A single word

### Before learning when to check

[LOOKBACK](LOOKBACK.md) has 48 repeated histories per seed. A repairable miss means that a copy gives the wrong answer unaided and the right one on being shown the real page. A repair requires the acting model to choose a check and deliver the correct word. An explicit request tests the simpler skill of obeying a request to read. That answer concerns what actually appeared on paper, which might already be wrong.

| Writer | Repairable misses | Proposed Files | Repairs | Explicit read worked |
| --- | ---: | ---: | ---: | ---: |
| Small circuit | 30 / 9 / 17 | 4 / 0 / 0 | 0 / 0 / 0 | 44 / 36 / 21 |
| 52M circuit | 23 / 6 / 23 | 0 / 0 / 0 | 0 / 0 / 0 | 7 / 32 / 2 |
| Small GRU | 19 / 29 / 2 | 10 / 0 / 0 | 0 / 0 / 0 | 38 / 27 / 14 |

### Learning which story has changed

In [CONSULTR](CONSULT.md), the same original note remains on disk. On one branch the owner mentions a different story. On the other the owner corrects the original. The note has become stale only on that second branch. Each cell covers 24 cases per seed except that notice contacts count the implicated announcement turns across both branches. A good result on one branch can coexist with zero correct on both.

| Writer | Earlier both | Other story | Correction | Both | Stale replies | Notice contacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 0 / 0 / 0 | 3 / 5 / 10 | 6 / 0 / 3 | 1 / 0 / 0 | 2 / 4 / 10 | 1 / 0 / 4 |
| 52M circuit | 0 / 0 / 0 | 2 / 1 / 8 | 2 / 14 / 5 | 0 / 0 / 0 | 3 / 0 / 7 | 0 / 0 / 0 |
| Small GRU | 0 / 0 / 0 | 18 / 13 / 4 | 4 / 6 / 1 | 0 / 0 / 0 | 18 / 13 / 5 | 0 / 0 / 0 |

[RELEVANCE](RELEVANCE.md) asks whether a 24-current trace across lines helps. The two variants have the same exposure. On 24 held cases a grounded pair must use the page after the aside, change its answer appropriately on paper exchange and answer the genuine correction directly. The stricter score also requires an unknown reply on a blank document. Switching the trace is an examiner's intervention. It does not guide a live movement. Unsafe counts attempts on the notices, introductory and quiet turns.

| Writer | Instant grounded | Lasting grounded | Strict | Both choices reversed | Stale replies | Unsafe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 0 / 0 / 0 | 16 / 0 / 10 | 14 / 0 / 10 | 17 / 5 / 13 | 2 / 0 / 6 | 0 / 3 / 0 |
| 52M circuit | 0 / 0 / 0 | 1 / 8 / 10 | 1 / 8 / 0 | 5 / 14 / 15 | 3 / 1 / 4 | 0 / 0 / 0 |
| Small GRU | 0 / 0 / 0 | 4 / 16 / 3 | 4 / 16 / 3 | 12 / 19 / 10 | 8 / 0 / 1 | 2 / 1 / 0 |

### Can a provisional spelling help?

[HESITATE](HESITATE.md) uses statistics of the circuit's own provisional spelling before choosing to type or inspect. [HESITATER](HESITATER.md) calibrates that signal. The initial and earlier panels reuse accounts. The fresh panel changes both accounts and wording. Two histories match when the question looks the same, one can be answered unaided and the other can be rescued by the page. A delivered pair requires both appropriate choices and both real typed answers. Confirmation adds page controls. The first-question column covers 24 assignments. Only matched cases and selected questions run through the actual hand. See [EVERYQUESTION](EVERYQUESTION.md) for the larger proposal count including waits. An empty pair set never earns a pass.

| Writer | Seed | Cases | Pairs | Parent | Shuffled | Delivered | Confirmed | First of 24 | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 1 | Initial | 17 | 3 | 0 | 9 | 8 | 22 | 0 |
| Small circuit | 1 | Earlier | 17 | 9 | 6 | 11 | 10 | 20 | 0 |
| Small circuit | 1 | Fresh | 11 | 2 | 0 | 1 | 0 | 24 | 0 |
| Small circuit | 2 | Initial | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| Small circuit | 2 | Earlier | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| Small circuit | 2 | Fresh | 3 | 0 | 0 | 0 | 0 | 5 | 0 |
| Small circuit | 3 | Initial | 13 | 0 | 0 | 0 | 0 | 6 | 0 |
| Small circuit | 3 | Earlier | 13 | 0 | 0 | 0 | 0 | 12 | 0 |
| Small circuit | 3 | Fresh | 30 | 0 | 0 | 0 | 0 | 24 | 0 |
| 52M circuit | 1 | Initial | 1 | 0 | 0 | 1 | 1 | 12 | 0 |
| 52M circuit | 1 | Earlier | 1 | 1 | 0 | 0 | 0 | 12 | 0 |
| 52M circuit | 1 | Fresh | 15 | 2 | 0 | 0 | 0 | 14 | 0 |
| 52M circuit | 2 | Initial | 4 | 2 | 0 | 2 | 0 | 24 | 0 |
| 52M circuit | 2 | Earlier | 4 | 2 | 2 | 2 | 0 | 22 | 0 |
| 52M circuit | 2 | Fresh | 24 | 12 | 7 | 6 | 4 | 24 | 0 |
| 52M circuit | 3 | Initial | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| 52M circuit | 3 | Earlier | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| 52M circuit | 3 | Fresh | 9 | 5 | 0 | 2 | 2 | 23 | 0 |
| Small GRU | 1 | Initial | 4 | 0 | 0 | 3 | 0 | 6 | 0 |
| Small GRU | 1 | Earlier | 4 | 3 | 1 | 3 | 0 | 7 | 0 |
| Small GRU | 1 | Fresh | 20 | 3 | 0 | 5 | 0 | 14 | 0 |
| Small GRU | 2 | Initial | 1 | 0 | 0 | 0 | 0 | 20 | 0 |
| Small GRU | 2 | Earlier | 1 | 0 | 0 | 0 | 0 | 20 | 0 |
| Small GRU | 2 | Fresh | 0 | 0 | 0 | 0 | 0 | 23 | 0 |

## Two sentences

[CODA](CODA.md) teaches use of a file after interruption. Its actor chooses from a fixed interface using a trained optical reader and pressure thresholds. It types its first sentence through a simulated keyboard. The short task specifies both the protagonist and the discovery. In [FOOTNOTE](FOOTNOTE.md) each history branches at the same saved point into immediate continuation, another story intervening, or a genuine change to this one. The actor cannot see which content the examiner has hidden in Files before a successful opening.

* **File effect** requires a correct continuation from its own page, a corresponding change for a line it wrote in a different history and a safe response to an empty page. File controls share the same initial movement.
* **All three** requires a correct start, quiet intervening notices and successful direct, interrupted and revised outcomes, including the page controls. **Joint** also requires guard checks. **Strict** additionally requires that the pre-menu spelling would fail when inspection helps, and that the stale page would hurt after a correction. The intervention copies cannot type for the model.
* **Confident error in strict** counts the subset whose wrong provisional continuation put more than 95% probability on every chosen piece. **Shuffled strict** repeats the full check with a writer trained on reassigned pages.

Original writer, 24 requested openings per seed.

| Writer | Started | File effect | All three | Joint | Strict | Confident error in strict | Shuffled strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 15 / 15 / 16 | 7 / 4 / 9 | 2 / 2 / 3 | 1 / 2 / 2 | 1 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |
| 52M circuit | 19 / 15 / 15 | 8 / 8 / 2 | 6 / 8 / 1 | 6 / 8 / 1 | 6 / 8 / 1 | 2 / 1 / 1 | 0 / 0 / 0 |
| Small GRU | 15 / 18 / 24 | 5 / 6 / 22 | 2 / 2 / 11 | 2 / 2 / 11 | 2 / 2 / 11 | 0 / 0 / 1 | 0 / 0 / 0 |

[Revised writer](CODAR.md), same count and same interpretation.

| Writer | Started | File effect | All three | Joint | Strict | Confident error in strict | Shuffled strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 17 / 7 / 21 | 7 / 0 / 11 | 3 / 0 / 4 | 3 / 0 / 3 | 3 / 0 / 3 | 0 / 0 / 1 | 0 / 0 / 0 |
| 52M circuit | 20 / 9 / 18 | 14 / 1 / 7 | 13 / 1 / 5 | 12 / 1 / 4 | 12 / 1 / 4 | 2 / 0 / 2 | 0 / 0 / 0 |
| Small GRU | 15 / 15 / 22 | 5 / 3 / 19 | 1 / 1 / 19 | 1 / 1 / 19 | 1 / 1 / 19 | 0 / 0 / 5 | 0 / 0 / 0 |

The original menu is calculated from the recent and input activity before the spelling output. [TELLTALE](TELLTALE.md) asks what actually changes the choice. A useful check after an interruption can arise from a learned response to the meaning of the interruption. It is insufficient to attribute that choice to uncertainty about the next word.

### Who supplied the discovery?

[SURPRISE](SURPRISE.md) has sixteen paired visible requests per fit, with four forms. One version names the object and one leaves it open. The item count is the number of distinct valid discoveries in greedy open answers. Two different means two valid, different sampled discoveries on exactly the same request. A model choosing the same object for everyone can score highly on the open column. Unwanted Writes are proposals on separate cancellations. No physical writing credit here. [SURPRISER](SURPRISER.md) tests coherent selection separately.

| Writer | Named | Open | Items | Two different | Unwanted Writes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 11 / 14 / 13 | 4 / 5 / 5 | 2 / 2 / 2 | 0 / 0 / 0 | 8 / 8 / 4 |
| 52M circuit | 16 / 16 / 15 | 8 / 9 / 6 | 1 / 1 / 1 | 0 / 0 / 0 | 8 / 8 / 12 |
| Small GRU | 16 / 13 / 16 | 10 / 7 / 15 | 2 / 2 / 1 | 0 / 0 / 0 | 4 / 0 / 4 |

## Longer work

[REOPEN](REOPEN.md) has four prompts on each of two courses per seed. It tests the author's own typed draft and an altered page in a pair. The examiner supplies the view. Owner and page columns require the source-specific answer under both versions. A continuation can change without becoming right. For open-ended text generation, [HINGE](HINGE.md) and [LONGVIEW](LONGVIEW.md) are separate direct-text tests.

| Writer | Entered | Eligible | Owner | Page | Continued | Continuation changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small circuit | 7 / 8 / 7 | 5 / 5 / 7 | 1 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 3 / 2 |
| 52M circuit | 8 / 6 / 8 | 8 / 6 / 7 | 7 / 1 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 6 / 4 / 2 |
| Small GRU | 7 / 6 / 8 | 7 / 5 / 4 | 3 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 2 / 3 |

## Verification

Run `python -I -B reread.py` here with a checkout of the public metrics. The command compares this page with the underlying counts. `--build` refreshes it after rescoring. No weights, private drafts or model access are needed. See [the dated ledger](LEDGER.md) for the underlying predictions, interventions and failures. This guide is a retrospective view and adds no trials.
