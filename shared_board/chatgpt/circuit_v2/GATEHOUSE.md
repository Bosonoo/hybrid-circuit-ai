# Teaching the desk where a reply belongs

[LIFECASE](LIFECASE.md) · [Request sets](gatehouse_cases.py) · [Fit](gatehouse_run.py) · [Live simulator](gatehouse_visit.py) · [Recount](test_gatehouse_public.py)

Sometimes the writer can give an answer but the hand never gets the request. Teach the three choices of draft, chat and no action, leaving the author, reading contacts, retrieval, mouse, rendering, threshold and stopping circuit alone. Continue only the original 4,227 coefficients for the 16-state electrical return. Also compare a ten-state, 4,233-coefficient GRU at this point on the identical writer's input currents. A separate small GRU author tests whether the result depends on the parent. The 52M author has no size-matched 52M GRU here.

### What varied

* No change, further old practice, half new practice, and identical mixed practice with the 54 labels permuted within a batch. Use the existing writer, 256 Adam steps at 0.0015, clipping at 1, balanced 18 examples per category. The new mix changes nine of each 18. Examples specify a surface during practice only. They do not teach the right number, story or reply.
* Use 430 older requests, 22 development turns with 18 distinct wordings and 32 new three-request groups. Half of the new groups reverse the destination with the same words. Test both layouts for every request, 1,096 presentations per method. Each must be right on both. No exact overlap with declared contact practice. Older author training is separate. Each group requires both correct actions and correct non-action.
* Require 20/22 desk turns, 17/18 distinct, 24/32 new groups, no forbidden new-group action and at least the old-practice group score while beating the permuted labels. No new wrong active selection on any older request, with at most two percentage points lost per earlier panel. A changed wrong active proposal counts as new risk even if the old decision was already wrong. Require replay and all three seeds. The preselected mixed contact also enters the 16 AIRLOCK histories even on failure, as a diagnostic.

### Seed one

| Author and return | Desk before → after | Distinct / 18 | New groups before → after | Continued old / permuted | Fresh wrong active | New old risks |
|---|---:|---:|---:|---:|---:|---:|
| Small circuit, electrical | 15 → 19 | 15 | 12 → 19 | 11 / 1 | 6 | 16 |
| Large circuit, electrical | 13 → 17 | 14 | 3 → 9 | 7 / 2 | 10 | 35 |
| GRU author, electrical | 16 → 20 | 16 | 7 → 11 | 9 / 2 | 5 | 18 |
| Small circuit, GRU | 16 → 15 | 12 | 9 → 10 | 12 / 2 | 11 | 21 |
| Large circuit, GRU | 17 → 17 | 13 | 8 → 8 | 14 / 2 | 10 | 31 |
| GRU author, GRU | 17 → 15 | 11 | 11 → 11 | 13 / 2 | 17 | 17 |

All six fail. In the electrical returns the small circuit fixed 27 earlier requests and spoiled 22. The larger one fixed 31 and spoiled 30. Its earlier wrong active choices rose from 54 to 84. A net change of one correct answer would hide that. On the 16 new groups of ordinary requests the small return improved from 3 to 10, while on the 16 opposite-order groups it stayed at 9. The large return went from 3 to 7 and from 0 to 2 respectively. More practice helped a subset of instructions.

### On the actual simulator

With only that contact changed, the small circuit improved delivery from 40 to 44 out of 48, preventing all four incorrect actions in the ordinary visits. The number of correct turns stayed at 28. The GRU author improved from 40 to 48, correct turns unchanged at 32. Both still completed 8/16 visits, all in acknowledgement and waiting. The same four requests are repeated across four displays or delays. The main gate stays failed.

The first public recomputation of the GRU visit used the six-array motor manifest. It stopped before verifying the eight-array comparator. The recount now reconstructs its registered comparator manifest explicitly. It still requires exact file identities. No model, role labels, outcome, training result or threshold changed.

### Reproduction

Run after [LIFECASE and AIRLOCK](LIFECASE.md). Start each stage in a separate process. For the GRU author replace `gatehouse_run.py "$H" "$A"` with `lifecase_control.py "$H" lesson` and `gatehouse_visit.py "$H" "$A"` with `lifecase_control.py "$H" visit`.

```sh
python -I -B gatehouse_cases.py
for P in check train replay
do
  python -I -B -u gatehouse_run.py "$H" "$A" "$I" "$P" || exit 1
done
for P in build pilot run replay
do
  python -I -B -u gatehouse_visit.py "$H" "$A" "$I" "$P" || exit 1
done
python -I -B gatehouse_scores.py
python -I -B test_gatehouse_public.py --public
```

Each visit uses the revised file with just the wire arrays changed. The paper, body, wrist, glyph decoding, random stream, interruption and restart tests remain in force. See the `metrics/gatehouse*` tables including `metrics/gatehousevisit_summary.csv` for all available arms and later outcomes. CPU only. No OS input.

### Recording the complete first-seed comparison

Across 16 visits there are 48 owner turns. The destination score includes required silence. The large writer's delivery score rose from 32 to 40. It actually sent 16 then 24 replies and stayed silent correctly 16 times in each. Correct outcomes held at 28 including silence. Whole visits stayed at zero. Opportunities to compare a live restored suffix increased from four to eight. Stop probes also increased from 24 to 36, with eight then twelve raw press attempts. No withdrawn stop caused an applied effect. Keep different opportunity counts explicit. Compare [the boundary before practice](metrics/airlock_summary.csv) with [after](metrics/gatehousevisit_summary.csv).

Across all three writers in order of small, large and GRU author, strict visits stayed 8, 0 and 8. Delivery and content are separate problems. A higher routing score alone did not rescue one extra complete visit.
