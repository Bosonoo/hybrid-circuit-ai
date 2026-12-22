# Why the writer lost the thread

[Registered comparison](LEDGER.md) · [Full interrupted visits](CARRYON.md) · [Counts](postlude_scores.py) · [Tests](test_postlude.py) · [One revision](CARRYONR.md)

## First 52M result

The same document survived 23 interruptions. The author continued correctly on only three of 24 assigned starts. We followed each missed continuation until its first failure, checking the actual denied and forced branches on the same physical surface.

| First outcome | Starts |
|---|---:|
| Delivered the requested continuation | 3 |
| Opening already invalid or failed | 5 |
| Failed even after reaching a readable document | 7 |
| Could have succeeded, weak or negative decision to inspect | 2 |
| Could have succeeded, echo comparison inhibited the request | 7 |

The seven echo cases exceed the predicted half of nine recoverable misses. The comparison is designed to stop the author from disturbing an answer the owner just gave, such as a request to say OK. This was useful on [earlier acknowledgments](FLYDESKR.md). The same rule was applied to words from earlier owner turns.

## Matched switches

Replace each access decision separately while keeping the writer's actual opening and acknowledgment fixed. The unchanged switch must reproduce the movement and output hashes of the corresponding recorded branch. Grade the first destination, actual opening of the file and continuation separately. For the prior acknowledgment there is no compelled branch here. Only proposed checks can be counted.

| Single change | Page requests | Correct replies | Extra requests on the earlier acknowledgment |
|---|---:|---:|---:|
| Unchanged | 3 | 3 | 0 |
| No owner-word inhibition | 17 | 10 | 16 |
| No correction inhibition | 3 | 3 | 0 |
| Positive initial drive | 5 | 3 | 0 |
| Always request when routed | 23 | 12 | 23 |

Turning off owner-word protection could have repaired seven continuations without losing one, but would also permit 16 extra checks on acknowledgments. This does not clear the simple repair condition, or demonstrate what the writer would have done on the next turn. Only a new uninterrupted simulation can do that. The next test asks whether the *age* of those matches was at fault.

For local replay with signed parents, run `python -I -B test_postlude.py` and `python -I -B postlude_scores.py`. It uses only CARRYON runs with a verified restart. Public tables omit every draft, snapshot and screen.
