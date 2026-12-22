# Does the question select the right fact in a real draft?

The [DUPLEX](DUPLEX.md) readers are trained on short matched accounts. Here they face the actual materials from [FORELEAF](FORELEAF.md) and [AUTHORSDESK](AUTHORSDESK.md). This is a frozen test of the word contact itself. A test fixture opens the first page. The writer makes no new movement or decision to look.

[Runner](deskbrief.py) · [Evidence](deskbrief_scores.py) · [Checks](test_deskbrief.py) · [Summary](metrics/deskbrief_summary.csv) · [Individual outcomes](metrics/deskbrief_bits.csv) · [Input receipts](metrics/deskbrief_images.csv)

## What the reader gets

Both surfaces are supplied through the existing calibrated pixel renderer. The first sixteen words of the initial request enter the owner side of a shared 32-row bank. The page supplies the other sixteen. The questions are observed separately. There is no retraining or character prefix. The scorer compares full-vocabulary maxima in the ten spelling positions up to and including the actual stop with the same margin as DUPLEX. An invalid opening stays in the denominator. The name must come from the actual start and the requested job and item from the owner. A character giving a different job to the one requested does not change the brief.

* **Paper.** Verified open FORELEAF return and single, two draws of each twelve requests. The two-turn request uses its first instruction. 48 draft histories, 24 requests, 12 job and item combinations. In bit columns, low to high, the four groups of twelve are return draw 0, return draw 1, single draw 0 and single draw 1. These are familiar development materials, even when a specific selector never saw them during training.
* **Desk.** Two requests with two actual deliveries each through the AUTHORSDESK simulated keyboard. Four positions in draw then request order. The field contains what arrived at the application. These are fresh renderings of the earlier interaction, and the new answers here are readouts. No extra credit for delivery.

Compare the original contact, original plain, revised joint, revised plain and shuffled lesson control. Then use the revised joint weights and reverse or zero the mark, hide either half, exchange the request with the next request in that group, or exchange only the manuscript with the other draw. The last two recompute the answer expected from the changed inputs. The twin draft is run under identical questions. It must reproduce the corresponding swapped outputs. The code checks that changing only the examiner's labels leaves predictions alone. The bank stays fixed throughout questioning.

A score suffix `hit` means the answer to the current history. `prior` also checks the original truth. `visible` means the target spelling was intact somewhere in the two sets of contacts. `peak` checks the maximum individual row with positive mass. `side` checks the larger mass summed across the intended source. These calculations receive the answer only after predicting it. Repairs and spoils compare correctness to the unperturbed joint reader. In counterfactual histories the desired answer can also change.

## Decision and first large result

At least 36 complete triples in 48 with 80% per role, at least six triples beyond both revised controls, at least 36 after changing requests, and at least 75% fully correct on at least six twin histories with distinct valid names. Report the four desk observations separately.

First large writer, seed 1. All 240 paper and 20 desk captures exact. Original signed contact 1 triple, original plain 6, revised signed 8, revised plain 2 and sham 2 out of 48. The revised signed reader answered 28 names, 18 jobs and 28 items. It reached 2 triples changing the request and 8/38 eligible on the other draft. Hiding the request brought job scores up to 22. Hiding the page removed all correct names. On the four real keyboard drafts the revised reader got just one name, no job and two objects. Both forecast directions held and the gate failed. The [next study](UNDERLINE.md) changes how the same contact practises.

## Run

Start from the matching DUPLEXR replay plus verified FORELEAF and AUTHORSDESK evidence. `$h` points to private fixtures. Use other available seeds and the reader configurations in DUPLEX. Each restart recomputes all input and score records including the controls.

```powershell
& $py -I -B test_deskbrief.py
& $py -I -B deskbrief.py $h onceballadlarge 1 local paper
& $py -I -B deskbrief.py $h onceballadlarge 1 local paper --restart
& $py -I -B deskbrief.py $h onceballadlarge 1 local desk
& $py -I -B deskbrief.py $h onceballadlarge 1 local desk --restart
& $py -I -B deskbrief_scores.py
```
