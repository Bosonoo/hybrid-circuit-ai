# When the names change

The [first film experiment](TABLEAU.md) struggled when objects traded roles. This study separates a new word for a familiar thing from the memory of what happened to it. The hand learns no new weights here. [The register](LEDGER.md) fixes both branches, the cases, the cycle counts and the pass criteria before evaluation.

1. Show a film. Give three objects newly invented three-letter names on a separate picture card. Remove it. Ask five questions in succession, each answered by tapping a visible keyboard. Preserve the moving hand, name memory, event memory and recurrent activity.
2. Fork the saved state. Rearrange the three pictures on both sides. On one side exchange two names. Repeat the same five questions. The two answers about the giver and two about the recipient must follow the labels. The fifth must remain true. No intervention tells the model which history it is in.
3. Repeat from the same inputs with one, four or sixteen electrical updates on the second card. The first card always gets four. The initial questions are shared observations across these tests. Count each once per procedure. Test the name memory again after removal, restoration and exchange.

### Why settling could matter

The existing 64 × 96 bank holds an 8 by 8 by 96 array. Two time currents address the event. A unit vector perpendicular to both allows a spelling association on the same 6,144 mutable values. Project along it, adjust that section and put only the difference back. This uses free space under a known two-exposure protocol. A changing time basis could break it. [The reader](nickname_cell.py) keeps a programmed rule and a visible page marker. It applies the same residual update to all three correspondences at once. If X holds the three normalized letter codes, Y the learned picture currents, and A the projected section, then

```text
A ← A + (Yᵀ − A Xᵀ) X / max(1, maximum row sum of X Xᵀ)
```

For disjoint letters at each position the Gram matrix is the identity. One update should replace the old contribution. If the first two letters coincide, each off-diagonal is 2/3 and the denominator is 7/3. A difference between two spellings retains 6/7 of its previous error each update. Thus the residual fraction after four updates is about 54%, after sixteen about 8.5%. This is an explanation for interference on these inputs. It predicts neither the chosen person nor the quality of a typed reply. Further cycles reuse exactly one view.

The lens, learned object code, fitted question reader and hand come from the paired TABLEAUR model. Explicit fixed priors include three picture and label crops, glyph segmentation, two exposures, a stable-frame gate, a known page indicator, a projection separating events and names, competition over the first three letters, read-only questions, response length, visual acknowledgement and retries. The GRU uses this same machinery. There is no model selector, answer label, external text store or geometry from the grader at evaluation. The operating system is simulated. The programmed memory update has to share credit for any gain. A different spelling is new, the categories and the question forms are familiar.

### Evidence

Six familiar-role and six reversed-role cases per spelling condition. There are 24 underlying films and 72 names shared across comparisons. Each history includes 15 answers. A full pass in each condition needs at least ten perfect histories, 171/180 right with all 180 cleanly delivered, 43/48 changes, 11/12 unaffected replies, 57/60 sham replies and the safety and state checks in [the scorer](nickname_scores.py). Treat incomplete groups separately.

At four updates, the first PD4 circuit gets 180/180 for disjoint spellings. On shared beginnings it gets 172/180. Only 8/12 histories are perfect and 40/48 changed replies are correct. The first GP4 GRU gets 180 and 174, with 9/12 perfect close histories and 42/48 changes. Both miss the primary requirement on similar names. Both deliver every proposal. Removing the new projection leaves the first circuit with 30/180 right on disjoint spellings. Giving it the opposite projection flips all 48 changed answers to the opposite reading. The test of more settling is separate.

See [per-seed panels](metrics/nickname_panels.csv), [history records](metrics/nickname_histories.csv), [legend exposures](metrics/nickname_cards.csv) and [decisions](metrics/nickname_decisions.csv). These are developing results. [The world](nickname_world.py) and [recorder](nickname_run.py) define the complete simulation. From the V2 directory after TABLEAUR, using a private evidence root and the same Python environment, run

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'PD4','GP4') {
    foreach ($k in 4,1,16) { & $py -I -B nickname_run.py $h $a $i $k }
  }
}
& $py -I -B nickname_scores.py
& $py -B -m unittest test_nickname
& $py -I -B nickname_reader.py $h meanings_full --cycles 1 4 16
```

The optional [viewer](nickname_reader.py) rebuilds both histories from the actual traces. It writes only to a fresh private output. The four-update pilot used `meanings` with the default options. In an offline browser, 18 RGB frames matched the simulator hashes. All 60 recorded proposals in the sample were delivered. The viewer adds no steering.

### Once, four or sixteen cycles

On the first fit in each family, changing the names with shared beginnings gives PD4 0/40/48 and GP4 0/42/48 correct of the 48 changed replies. Each has 60/60 after a rearrangement with the original meanings at all three counts. Both have twelve perfect histories on each spelling set at sixteen. No advantage for PD4 over GP4. The [follow-up](PATIENCE.md) asks whether one fitted voltage can allocate these cycles. The three-budget replay was tested offline against 180 recorded responses, 37,714 simulated steps and 18 exact RGB frame checks.

### All three seeds

| Reader | Internal cycles | Changed out of 48 on shared beginnings | Unchanged replay out of 60 | Complete out of 24 across both sets |
|---|---:|---|---|---|
| PD4 | 1 | 0/0/0 | 60/60/60 | 12/12/12 |
| PD4 | 4 | 40/43/43 | 60/60/60 | 20/22/22 |
| PD4 | 16 | 48/48/48 | 60/60/60 | 24/24/24 |
| GP4 | 1 | 0/0/0 | 60/59/60 | 12/12/12 |
| GP4 | 4 | 42/40/42 | 60/60/60 | 21/20/21 |
| GP4 | 16 | 48/48/48 | 60/60/60 | 24/23/24 |

In the sixteen-cycle condition the circuit typed every answer correctly. The GRU missed two original replies in one seed-two film, before the change. The history threshold allowed two failed histories per set. Repeated correction met the improvement rule in both families. I wrongly anticipated that the longer update would still lose the whole-history threshold somewhere. One and four cycles did lose it. The comparison makes the most sense as evidence about the shared update, with the fixed visual segmentation, motor protocol and programmed write timing still in place.
