# Did it choose the right time to reread?

[Plan and first recount](LEDGER.md) · [Calculation](lookvalue.py) · [All binary cases](test_lookvalue.py) · [Fits](metrics/lookvalue_fits.csv) · [Twin decisions](metrics/lookvalue_pairs.csv) · [Question-level sensitivity](metrics/lookvalue_exchange.csv) · [Source hashes](metrics/lookvalue_sources.csv)

A writer can improve by looking at every page. A second writer can avoid mistakes by never looking. Neither result establishes that the writer can tell when a particular memory is unreliable. Here we hold the number of proposed checks fixed and test which draft the writer chose to check.

## Three large writers on the same invitations

The primary data come from [FLYDESK](FLYDESK.md). Each 52M writer received twelve requests and two random streams per request. The two attempts share the request, and can result in different names. The model had to go back through the visible Files control, move to the field and type its continuation. This is a short marked simulator task. A timeout stays in the denominator.

| Seed | Correct normally /24 | No access | Compulsory access | Requested / viewed | Repairs | Strict uses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 8 | 16 | 13 / 13 | 8 | 7 |
| 2 | 20 | 20 | 17 | 0 / 0 | 0 | 0 |
| 3 | 16 | 16 | 15 | 0 / 0 | 0 | 0 |

A strict use requires a correct continuation with a legible view, failure with access blocked and the page blanked, and the other writer's name and required topic on the other page. The first fit saw 23 continuation opportunities and the others 24 each. For seed 1 five of the 13 checks made no difference to success. The other two fits avoided three and one losses respectively by leaving the paper alone. No fit missed a beneficial opportunity in this immediate task. It is still hard to show discrimination when a uniform policy can tie every total.

## Spend the same number of checks differently

For each attempt calculate `B = correct(forced) − correct(denied)`. It can be −1, 0 or 1. Let `a` be the original decision to ask for the paper. The gain from the chosen assignment over exchanging the two choices is `(a₀ − a₁)(B₀ − B₁)`. A coin choosing between those two assignments gives up half that gain on average. This keeps the number of *requests* constant. Reassigned checks use measured outcomes from the controlled forks. Movement time and successful views may change. Each ordinary result agrees with its matching forced or denied fork.

Count only pairs where both names are valid and different and both forks could attempt contact. For the later name require a successful acknowledgment as well. For the two separate CARRYON studies also require a preserved page after acknowledgment. Keep all individual outcomes separately in the first columns of the fit table. A pair can distinguish the two policies only if one writer asked and one did not, and the two benefits differ.

| Seed | Eligible pairs /12 | Different benefit | Informative choices | Actual | Swap | Coin expectation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 2 | 1 | 15/18 | 14/18 | 14.5/18 |
| 2 | 8 | 1 | 0 | 16/16 | 16/16 | 16/16 |
| 3 | 8 | 1 | 0 | 16/16 | 16/16 | 16/16 |

Only one decision favoured the writer. Reversing the assignment for that one invitation changes the entire advantage. Pooling repeated invitations across seeds gives only one nonzero invitation, hence one of the two possible sign assignments matches the observed advantage. This is a sensitivity check under an exchange assumption. It cannot establish a population effect. The retrospective target required two informative decisions, more helpful than harmful and one expected extra answer per seed. All three missed.

The later name question had one informative favourable assignment on seed 3. On [CARRYONR](CARRYONR.md) seed 1 the interrupted continuation gave three helpful assignments with no adverse ones. This uses a revised inhibition rule and different history. [FLYDESKR](FLYDESKR.md) and [CARRYON](CARRYON.md) also reuse earlier writing. These are secondary comparisons on overlapping starts. [SELFDOUBT](SELFDOUBT.md) changes the decision inputs themselves. [AUTHORSDESK](AUTHORSDESK.md) separately tests long-form writing. None of these comparisons asks the model to detect a contradiction while it is still composing a sentence.

## Public replay

Run `python -I -B test_lookvalue.py` from this directory. The calculation requires only Python 3.10+ and the CSV inputs. The test exhausts the binary two-attempt outcomes and checks the grouped exchange. `python -I -B lookvalue.py --build` regenerates the four tables when new original or revised sets have restarted. Each group requires all 24 starts, a complete report and an independent process replay. Fields `swing` and `coin_twice` are in half answers when comparing to the coin. `neutral` means the correctness measure did not change, even if the words, movement or effort did. No access to the checkpoint, private drafts or alert labels is required. No model was fitted here.

### Second refresh

The next verified replay brought the public comparison to 30 panels and 360 pairs. The three large writers' short continuation totals and inspection counts are unchanged. The added panel keeps its separate family and seed. The [long draft trial](SEQUEL.md) changes both the time preceding a check and the request to continue.
