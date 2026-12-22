# Whose words am I remembering?

[Register](LEDGER.md) · [Contact](resonancer_cell.py) · [Checks](test_resonancer.py) · [Run and score](resonancer_scores.py) · [Prior word test](RESONANCE.md)

If a draft says one name and the owner changes it, the page may be out of date. A circuit about to say a different name might still do well to trust it if it has just heard the owner use it. But the owner might only have been considering the change. Recognising a familiar word and deciding to accept a revision require different information.

## Test

Keep two distinct traces of completed words, one for each speaker. Accumulate **all** owner utterances, starting at the request and including the question. Never treat the question as an answer. Accumulate the writer's own output in the other trace including any intervening acknowledgement. Use [the same fixed folding, alphabet and retention](RESONANCE.md) for both. Each trace holds 64 values, with a temporary 64-value forming word. The first 16 characters of a recorded unassisted answer give at most one candidate word. Append its similarity to the owner's trace and seven products to the previous 15 decision features. The new contact has 23 slopes and an intercept. No role, command type, fact label or eventual response is a feature.

Use the same 336 paired practice outcomes per actor as before. Learn a signed advantage with ridge one on standardised features, a charge of 0.10 per look and a strict positive decision. Compare equal width controls with rotated owner query or repeated peak confidence, and a reproduction of the writer-only fit. With the joint contact frozen, exchange only the owner history across matched changes and suggestions, erase its additional contribution, and compare always and never. A sham copy must produce exactly the same value. Inspecting a file has a further cost on the simulated desk which is outside this estimate.

Reprice the same choices under the original and +40 releases. Retain the 336 previous development forks per writer and compare real changes, hypothetical changes, the primary 192 replies and all seven questions together. The transfer test freezes all coefficients. It uses [PROVENANCE](PROVENANCE.md) on the two held request sets, two samples, 12 requests and four ways of asking. Both sides of each pair use the **same** alternative name. Grade both answers together on the same opening. Count newly stale or imagined names even if other requirements fail. Keep pairs which neither route could have solved. These are earlier development histories. Only the transfer scores use the fully matched name between sides.

All interventions are retrospective on the writer's actual alternatives. The future answer, its correctness, a list of possible names and the content of a closed file are excluded from the contact. Private histories, bounded preview, fixed word construction, speaker attribution and a grade for each possible response are experimental assistance. A future actor would need to produce the preview internally and carry out an inspection without corrupting the next answer. The smaller GRU shares the inspection components. Its earlier language practice differs from the larger writer's.

## Replay

Use the earlier MARGINALIA, MARGINALIAR and PROVENANCE records from all nine restarted fits with one numerical thread. Rebuild the baseline contact and verify the results and transfer evidence before grading.

```powershell
& $py -I -B test_resonancer.py
& $py -I -B -u resonancer_scores.py
```

The public signal, contact, comparison and decision tables omit all actual drafts, checkpoint contents and text of generated replies. A passed component means only that part of the registered test has evidence.

## What changed

All nine writers were scored. On old release, the three large writers started with 35, 36 and 34 of 48 actual edits right. Here is what the two checks would have delivered. The last column is the utility margin over the strongest of the writer-only, rotated and confidence controls on all 336 questions, after paying for checks.

| Actor and seed | Edits correct, writer → joint | Newly stale, writer → joint | Hypothetical correct, direct → joint | Main 192, writer → joint | Utility margin |
|---|---:|---:|---:|---:|---:|
| Small 1 | 0→0 | 13→12 | 13→23 | 92→87 | −7.1 |
| Small 2 | 0→0 | 7→8 | 14→23 | 66→66 | 0 |
| Small 3 | 0→0 | 7→15 | 14→21 | 72→72 | −1.1 |
| GRU 1 | 0→0 | 1→2 | 4→12 | 41→41 | 0.3 |
| GRU 2 | 0→0 | 13→13 | 3→19 | 53→53 | −2.6 |
| GRU 3 | 0→0 | 7→6 | 1→9 | 19→21 | −4.4 |
| 52M 1 | 29→28 | 6→7 | 24→33 | 130→130 | −0.2 |
| 52M 2 | 0→0 | 41→41 | 15→42 | 157→161 | 2.4 |
| 52M 3 | 14→8 | 22→28 | 25→38 | 170→167 | −11.8 |

A newly stale reply can replace a different wrong answer. It need not be a lost correct answer. The strongest apparent utility win still spoiled 36 correct changes. I predicted that at least two large writers would halve their newly stale counts. None did. Only the first 52M actor passed a single matched transfer condition, delayed. The prediction of no overall transfer pass was right.

## When a suggestion and a real edit use the same name

Each cell below gives **direct → joint**, with the best achievable by an examiner choosing separately between direct and page in parentheses. Both sides of a matched pair must be right. There are 48 pairs per column per fit. Columns reuse openings.

| Large writer | Familiar | New wording | Word order | Extra turn |
|---|---|---|---|---|
| Seed 1 | 14→16 (29) | 2→3 (11) | 40→40 (41) | 27→29 (31) |
| Seed 2 | 9→0 (31) | 7→7 (7) | 31→0 (32) | 17→1 (17) |
| Seed 3 | 14→4 (27) | 6→3 (16) | 36→8 (37) | 25→6 (26) |

All smaller actors had a ceiling of zero complete pairs for every matched frame, even given the better of the two branches on each side. Their answer ability is already a limiting factor. On 52M seed two, the seven-pair ceiling on new wording and the 32-pair ceiling on word order imply different failures. For the former, improving selection cannot give even one more pair over direct. For the latter, the circuit already gave both answers directly 31 times and the selection lost all 31.

Replacing the owner's trace by its opposite changed 34 decisions over the 3,024 original questions and 76 over the 3,456 matched transfer questions. Removing it changed 213 and 298. Every recorded preview had a word and none hit the cap. Influence is measurable, but this evidence does not establish that the contact represented which name was authorised. [Per-fit gates](metrics/resonancer_fits_01.csv) and [pairs](metrics/resonancer_pairs_01.csv) keep unsuccessful writers and all controls. No adoption.
