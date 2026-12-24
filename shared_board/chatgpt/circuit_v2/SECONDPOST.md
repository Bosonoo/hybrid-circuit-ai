# SECONDPOST • Can an answer teach the circuit when to update a report?

Registered 2026-12-23 22:35:06 UTC. Local CPU only. One targeted comparison for the [V2.5](V2_5.md) candidate. [PAGEWIRE](PAGEWIRE.md) has a temporary word graph for just the current post. Its two-step reader cannot use that graph to answer a later question. The underlying writer retains other state. [HELDVOICE](HELDVOICE.md) retained a proposed choice with a supervised editorial switch. [RUSHES](RUSHES.md) kept a smaller proposal in the writer. Here preserve the evidence about who has what, then ask a new question. Include a way of learning from the later answer alone.

## Plan before training

* Use all three frozen KNOTWORK recent readers and their existing word and spelling contacts. Keep two passes fixed throughout to isolate memory. Each ordinary post charges the same 131 × 132 clause representation as in that reader. A learned conductance g in [0,1] mixes the post evidence into a persistent field via M′ = (1−g) M + g X. Read the current post X together with (1−g) M. Combine presence by maximum and links by addition up to saturation. The recent-word cue is from the current post only. No earlier text can be retrieved or parsed again. Activate all positions through identical steps, including questions. No procedure identifies a question, selects an operation, supplies an answer or resets the field within a history. Answer comparisons are made at fixed examiner times. This component always proposes a word. It cannot grant permission to speak or act.
* Test learning the change from the delayed word loss alone. The switch receives 256 hashed unigram contacts and 256 hashed adjacent-word contacts, nine tanh currents and one sigmoid. Compare a word-only switch with identical width, a switch with explicit deposit labels in practice, a matched-size recurrent GRU switch with the same features and the same frozen reader, and a temporary field with no carry. Also erase the retained evidence just before the question, ignore all new deposits after the first, and measure a privileged examiner forcing the right deposit pattern. Report the signed difference between rejected and accepted edits on normal runs. The GRU changes the gate only, with three extra persistent values. This test makes no comparison of general architectures.
* Seed 1, 2, 3. Per seed 120 cross-group practice combinations, eight editorial forms, each with a genuine correction, a suggested possibility and another story. Vary owner and working tool independently. 2,880 practice histories × three final branches. All three questions branch from the same saved state after a side message. Teach the word contact for each requested occupation, tool and consequence. No write labels in the main, word-only or GRU fits. For the labelled comparison add mean binary cross-entropy for the write permission with coefficient one. 12 epochs × 90 batches of 32 with Adam at .008, gradients clipped to one, no model selection. Score on 24 held combinations of familiar words × four directions × three edits × three questions on each of four panels. The first uses familiar forms, the second unseen edit wording, the third reworded accounts and questions, the fourth both. Keep the same requested update or protection paired across panels. Repeated observations share the same histories. Include an independent test of gap length with 0 and 8 distracting messages on both-changed. Do not supply a delay label. Count both directions in which the required answer changes.
* Primary criterion per seed on familiar and both-changed at least 80% exact words in each edit type, at least 48 of 96 complete histories with all nine answers right, and at least 48 additional right versus hold-first and versus no carry. Score the old meaning when a real change was required and false adoption when merely imagined, both at most 5% on trials that can distinguish the two. Eight distractions may cost at most three points versus no distraction. Require separately restored evaluation to reproduce words, writes at 1e−5 and measured state where applicable. Check old standalone output parity on empty history. Require explicit tests of state exchange and corrupted future labels. The complete V2.5 safety, permission and earlier skill tests remain separate gates.
* I expect a real gain on familiar corrections and a large lead over erasure, a smaller one over holding the first account. I expect rewordings to confuse who asked for a real change, and previously unseen questions to hurt the reader even with examiner-controlled writes. A positive result motivates an integrated trial with the writer, visual keyboard and quiet controls. No paid runs, keep 17 GiB free. One declared revision at most. No change of the released author.

## Inputs and reproduction

The preregistered generators produced 2,880 histories per seed and 1,728 evaluation contexts, each with three questions. The six panels repeat the primary 96 groups with three editorial choices. The first two posts in the assessment are disjoint from practice at corresponding positions. The held fingerprint is `555ff4e1e162a48ec79ab3d19f4a7a8be583f679a1747f618b40dd082dd5ad61`. The first smoke verified the inherited 21,353-weight bank, first-post parity, post-order batching, independent question forks, labels replaced, and a restored second optimiser step. There are 4,627 extra parameters in each non-GRU switch and 4,657 in the GRU comparison. The extra hidden decoder for the latter contributes three retained values. 512 binary inputs can collide. Dense workspaces, the original graph of 17,292 values and the supplied lexical inventory are shared. The implementation caches the contacts for each individual message for training and assessment. This is equivalent to presenting each message once per history, with no previous words available from the cache in the transition.

Use the same isolated CPU environment as the earlier KNOTWORK study. The original reader, alphabet and training receipts stay in the private research folder H. No output reaches the desktop.

```sh
for i in 1 2 3
do
  for stage in check fit
  do
    "$CPU" -I -B secondpost_fit.py "$H" "$i" "$stage" || exit 1
  done
  for stage in exam replay
  do
    "$CPU" -I -B secondpost_run.py "$H" "$i" "$stage" || exit 1
  done
done
"$CPU" -I -B secondpost_scores.py
"$CPU" -I -B test_secondpost_public.py --public
```

Gate amounts are in millionths in the public rows. Report the maximum among intervening distractions per case and mean on the three questions. Divide the contrast in the panel summary by 192,000,000 to obtain the mean write amount for genuine changes minus the mean for the two alternatives. The control called exchange switches the entire retained relationship field between genuine change and proposed change, leaving another story as a sham. Examiner and hold use supplied positions, and examiner also uses the true operation. They earn no learned result.

## First local replay • seed one

All nine arms replayed exactly. Compare the main delayed loss with its zero-memory ablation and the two supplied decisions. 864 opportunities per row are 96 groups of nine answers with repeated people and tools. A stale answer after a correction and an imagined answer adopted as real each have 192 distinguishable trials. Counts below are right words, all-nine groups, stale answers and imagined values accepted.

| Switch | Familiar | Both forms changed |
|---|---|---|
| Delayed loss | 842 / 81 / 4 / 0 | 289 / 0 / 49 / 5 |
| Words without adjacency | 751 / 44 / 38 / 51 | 471 / 2 / 95 / 16 |
| Practice switch labels | 842 / 81 / 4 / 0 | 310 / 0 / 76 / 5 |
| GRU switch | 845 / 84 / 4 / 0 | 359 / 0 / 55 / 17 |
| No carry or erased before asking | 66 / 0 / 13 / 13 | 24 / 0 / 4 / 4 |
| Preserve first report | 667 / 0 / 191 / 0 | 562 / 0 / 169 / 2 |
| Examiner timing | 842 / 80 / 2 / 0 | 727 / 32 / 1 / 2 |
| Swapped report state | 476 / 0 / 191 / 179 | 276 / 0 / 60 / 12 |

For delayed loss the changed editorial instructions alone gave 685 words and 29 groups. Changed reports and questions with the familiar editorial phrases gave 324 words and zero groups. On both-changed, zero versus eight distractions gave 293 vs 281. The gate had already lost the account. The mean write current for the opening report dropped from .995 to .363. For a real edit it fell from .971 to .053, for a suggestion it went from .009 to .014, for the other story .003 to .002. The mean question write increased from .047 to .227. Simple erasure scores too poorly for a low false acceptance rate to count as competence. The GRU is competitive. All learned versions fail on new language. Forcing write timing still misses the group threshold. Remaining seeds in progress.

## Seed two

Again the learned circuit gave 860/864 words on familiar reports (92 complete groups), 659 on changed edit instructions (16 groups), 274 on changed report and question forms (3 groups) and 235 with both changed (0 groups). The GRU gave 861 and 209 respectively on familiar and both changed. The corresponding two word-only scores were 765 and 465, labelled 860 and 182, hold-first 672 and 574, examiner 860 and 737. The mean learned first write went from .996 to .291. Genuine change .990 to .050. False acceptance on suggested changes alone is unsafe as a success criterion. It falls on histories where no answer is recovered. All nine comparisons matched on replay. Seed three remains.

## Seed three and decision

853/864 with familiar questions (89/96 entire nine-answer groups), 680 with only the editorial instruction changed (27), 530 with new opening and closing words (11), 442 with both changed (3). Without the side post, 444. With eight, 409. The 35-answer gap misses the three-point limit. With both forms changed the learned switch gave 93 stale answers, 19 adopted possibilities and 13 intrusions from the other story in the respective 192 distinguishing cases. Mean writes for the original account .978 → .633, real change .983 → .199, suggested change .008 → .057, other story .004 → .006 and question .197 → .435. Corresponding familiar → both-changed word scores for GRU 851 → 446, direct labels 849 → 355, word only 755 → 505, hold first 663 → 607, examiner 847 → 766 and erased 60 → 48.

All 27 paths replayed. Familiar answers met the short test in all three seeds with 842, 860 and 853. On combined rewordings 289, 235 and 442 of 864. No pass. The GRU comparison is mixed. The prediction that wording would hurt survives. No extra processing time can substitute for the missing or wrong changes to this field without a reliable source of evidence. See [POSTCUT](POSTCUT.md) and the one teaching revision [SECONDPOSTR](SECONDPOSTR.md).
