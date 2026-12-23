# Can the person who owns the working tool use it in the story?

Keep every WICKERR and WHETSTONE result and decision. New hypothesis. A signed local connection between a person and an item will help the writer give the right person an action, especially when the same words assign the same device to someone else. This can fail even when a separate classifier gets the answer. No exam-time classifications, supplied plan, filtered verb, answer replacement, search, sentence template or verifier. No graphics or motor credit for this direct-text study.

Fix seeds 1/2/3. Use the same local forecast author and 128 WHETSTONE practice batches with exactly the same spelling targets, Adam, learning rate, order, eight epochs, rank, cap, split and replay. The WICKERR varied window and its pooled control come from exactly equal letter and auxiliary-label practice. Choose this comparison before seeing its replays. Discard all three classification outputs. Keep a 32 by 32 signed trace and delayed 32-value inquiry within the same recurrent state. Compute from the actual pieces of the present owner turn only, using the fixed existing tokenizer, its letter traces and word boundaries. Complete any pending keys at the reply boundary. Keep tanh of inquiry through the matrix and tanh of inquiry alone as 64 currents through the reply. The other 64 take pairwise averages of the live 128 forecast currents. All earlier memory, reply generation and personal associations in the main author continue. No new event trace across different requests in this comparison. Expect that to limit delayed results. The supplied user and reply boundaries are a real limitation.

Three new fits per seed. Use linked, pooled, and linked with just the 64 relational channels shuffled in fitting using the existing bijection. Each gets the same extra state and fitting work. Compare against original local author and WHETSTONE live. During the exam keep the other history and sampling draws fixed. Transfer only the new currents separately between same-item opposite-owner twins and between opposite-working-item twins. Test sham, reversals of order on replay and exact continuation in a fresh process. Require zero-influence parity, shifted future invariance, exact target alignment, no classifier, teacher message or shortlist at inference, and equivalence to the streamed letter sensor to 0.001. Stop and report any integrity failure. Run a two-batch technical test before behaviour. Use local compute, zero new spend, 17 GiB free disk floor.

Keep the FORESHADOW 3 × 96 questions per wording set, 96 direct stories per set, earlier skills and 128 delayed histories. Report whole stories, first usable event in order, prose overlap, causal exchanges, complete groups, unsolicited speech, stop and name retention. For each seed and wording require at least ten more broad events than each of pooled, shuffled, local original and live, ten strict ordered stories, three complete four-way groups, five fewer broad successes on each swap and at least five more opposite-owner pairs with the right first job than pooled. Keep the WHETSTONE regression limits relative to the local original. No new broken silence, answers to cancelled requests or loss of complete positive continuations. Even a positive result applies only to the designated worlds and wording families, not open storytelling. Predict better short job answers and more right job mentions on familiar accounts, but at least one failed event and interruption criterion. If role answers improve before stories do, inspect the actual writing before another fit.

This is the [registered design](LEDGER.md) for an open experiment. See the original [forecast writer](FORESHADOW.md), [spoken output comparison](WHETSTONE.md) and [local connections](WICKERR.md). No new author has qualified.

## Technical status

The first two practice batches contain 62 owner turns. The original writer matched the new one at initialisation on 384 steps including changed-future checks. The streaming path and original word inputs agreed to within 0.000000239. The full 3,968 seed-one practice turns had a largest absolute error below 0.00000048. All three two-batch spelling fits reproduced the first post-restart epoch. Their final practice losses were 0.11945 / 0.12125 / 0.12131 for linked, pooled and shuffled. They are engineering checks only. Full comparisons remain open.

The alphabet contains 4,088 base pieces and eight special positions. The leaky sensor uses a fixed numerical table of 4,096 × 209 constants. Each piece has at most one alphabetic run, with a possible leading delimiter. [The cell](rattan_cell.py) precomputes the same affine change as reading the constituent letters. The added region has 14,371 frozen parameters after discarding the learned class outputs and contributes 1,562 live values. [The converter](rattan_pack.py) checks every practice post and [the trainer](rattan_train.py) matches every target and the mask. [The reader](rattan_exam.py) carries one continuous state per stream, 30,015 values in total. A new message resets the local word and association region. The rest of the author continues. The examiner can exchange the 64 final currents through a separate diagnostic branch. No other state crosses histories. No received ground truth or answer candidates are used.

Run after both the relevant WICKERR and WHETSTONE stages in the same local environment. The full comparison needs the original local forecast and the WHETSTONE live results for that seed. The test in a separate process reopens a saved numerical state from before writing, including the future sampling draws and frozen author identity. It also reruns all ordinary and exchanged panels in reverse order.

```powershell
$archive = $env:CIRCUIT_V2_HOME
$seed = 1
python -I -B rattan_pack.py $archive $seed tiny
foreach ($arm in 'linked','pooled','shuffled') {
    foreach ($leg in 'pre','fit') {
        python -I -B rattan_train.py $archive $seed $arm cpu tiny $leg
        if ($LASTEXITCODE) { throw $leg }
    }
}
python -I -B rattan_exam.py $archive $seed cpu cuda linked tiny check
```

Use `full` instead of `tiny` for the packing and fitting stages of seeds 1 to 3, then run `rattan_exam.py` with `cpu cuda` and each arm followed by `full exam` then `full replay`. After the tables exist, use `python -I -B test_rattan_public.py --public` for independent recounts. The code and training checks precede the first publication of the measurement tables.

## First full linked replay

One seed so far, development requests. On familiar wording the earlier evolving author and the linked author respectively included the correct worker 33 and 73 times in 96 stories. The full broad event count rose from 27 to 59, with 5 of the 24 worlds right on every assignment, up from zero. The familiar short occupation question rose from 39 to 85. On the next two wordings the event counts went 16 to 29 and 13 to 13. The linked author matched 717 of 851 familiar sentences exactly to practice. [Direct roles and events](metrics/rattan_panels_01.csv).

This failed after interruptions. It withheld a story on 28 of 32 legitimate requests in **each** condition. Whole positive histories were 0/32 with a real change, 1/32 with a hypothetical and 2/32 with an unrelated story. It missed one cancellation and answered the separate addition question correctly in only 31 of 128 total histories. [Delayed cases](metrics/rattan_interrupt_01.csv). The clear gain in worker binding is preliminary. The control fits, held repetitions and masked readings are still required. The first pooled replay attempt stopped in a cooling wait after 24 clock advances. There was no completed panel from that attempt. Use [paced_text.py](paced_text.py) to repeat this computation at low local GPU utilisation.

### First controlled seed • 23 December 13:01 UTC

The complete controls give 35 / 16 / 13 events for pooled, 26 / 13 / 13 for shuffled, 27 / 16 / 13 for the incoming live writer and 59 / 29 / 13 for linked. Denominators 96 per wording and 24 four-way groups each. The linked writer had 5 / 0 / 0 groups and reached 3/96 requested interrupted histories against 1/96 incoming. Its common job answer went from 39 to 85. On far it went from 35 to 59, with no event gain. No new early noise, stop loss or cancellation errors in the paired decision, but the broader retention test failed. Common sentence reuse 717/851. [Masked reading](READERSHIP.md) did not favour linking. No promotion.

### Second linked replay • 23 December 14:24 UTC

The linked writer changed worker binding 28→81, tool 88→86, compatible signal 81→86 and broad events 22→70 out of 96 on common wording. Eight of 24 four-way groups succeeded. The familiar occupation follow-up rose 37→82. Event counts in the two other wordings were 6→21 and 12→13, with 1 and 0 complete groups. Of 852 common sentences, 745 match a practice sentence after splitting at sentence punctuation and retaining lowercased words including names. A new cancellation mistake counts against the linked course. Waiting for the two control replays and the masked reading. No promotion.

### Second comparison • 23 December 16:10 UTC

Pooled scored 29 / 7 / 11 of 96 complete events in the three wordings, shuffled 25 / 4 / 15. The larger result on familiar accounts did not carry through the smallest [masked test](READERSHIP.md), where pooled got 53/72 and linked 50/72. No positive interrupted completion in the linked fit, one new action after cancellation. The earlier skills requirement also failed.

### Third linked writer and decision • 23 December UTC

The final common comparison changed correct worker 25→81, tool 93→90, signal 92→89, broad events 23→71, exact group of four 0→7 and occupation follow-up 31→72. The three forms had 71 / 33 / 20 events versus 23 / 16 / 16 for the incoming author, 27 / 17 / 19 for pooled and 15 / 5 / 8 for shuffled. Denominators 96 per form. The third author did not finish a positive interrupted history, made three additional responses after cancellation and missed the retention test. It reused 688 of 851 common sentences. The lookup compares word sequences against the 3,584 synthetic practice stories and retains names. The separate [reading](READERSHIP.md) hides the model identity.

All three fits improved on the immediate mechanical check for familiar requests. Only the third improved the furthest form by more than one story. No promotion. The third replay resolves the earlier pending comparison in [BOOKROOM](BOOKROOM.md). The same language capability still has to survive reading, selection and delivery on screen.
