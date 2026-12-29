# PROMPTLINE • can a decision govern the writer's actual reply?

## Decision before connecting either reader

The mixed [DUOLOGUE](DUOLOGUE.md) test gave Equal 37 of 144 groups, up from 28 for an earlier fitted decision system. Its mistakes include 56 newly unwanted decisions. On the isolated [STAGEBOX](STAGEBOX.md) branches the later Joint **author** proposed 49 unwanted starts, withheld 100 of 144 requested replies and achieved zero complete groups. [CALLBOARD](CALLBOARD.md) could bring a first word back by removing the quiet signal but also revived unwanted responses. We need to know if learning to choose a voice changes the words that actually follow. All earlier failures stand.

* Reuse the 2,560-update Joint writer, without Forward or changes to its bank, spelling contacts, mark detector or strength of the quiet signal. Replace only its 7,047-coefficient command reader by **Equal** or **Together**. They saw the same examples in the same order with and without the paired training loss. Verify matched starting values, surfaces, 4,096 updates and saved restart. The new command input reuses the fixed 640 to 96 projection from DUOLOGUE on live sixth-layer activity at the last piece of each word. Count the 61,440 fixed projection values in addition to the fitted budget. The visual word features and bank recognition remain the same, as does the route offer. Do not run a parallel decision maker, supply a target, classify by words outside the circuit or override its output.
* First verify exact agreement on a neutral read with the original, including the input prefix, sixth-layer contacts, initial and final state and the first real emitted sequence. Check output and actor identity after removing the new path. Test an independent request, padding and wrong-length rejection. Use one process and one active author. Prior state is immutable across alternatives. Execute the ordinary command competition and free autoregressive continuation through stop or 128 pieces. Subsequent writer responses have no access to a scored branch.
* Primary diagnostic uses the 24 earlier saved states immediately after the actual account. Reuse all 72 matched groups, 288 branches. Both voices use the same words. Change order and which instruction applies. Test the later reader on the later author's actual state. This is a single-turn intervention after a **common** account. Recompute the identity, saved state, old controls, ingredient fingerprints and released proposals. Preserve the first unmasked and allowed token, wrong command, answer proposal, actual stop, visible text, illegal pieces, all mentions and the earliest differing choice. Verify exact independent reverse replay from disk. Count 24 histories with repeated questions. These were examined before this study and cannot establish transfer to a new source.
* Use STAGEBOX rules. A good release group must respond to both real requests and remain silent on both rival requests. Also count groups where both replies finish with all three requested facts and no invalid attempt. Preserve the separate raw score, losses, introduced violations and gains. Naming the cast does not establish a coherent story. Test time, speaker and choice separately. Compare Equal first against Joint and then Together. Require at least 12 more raw release groups and six more named groups versus Joint, at least six and three more respectively versus Together, no net decline on any family, no lost named group, no newly unwanted starts, no added illegal proposals and no more than two previously successful named replies lost per comparison. No advancement on a threshold-only or aggregate improvement.
* In a separate continuity check, use the substituted reader from the **first** incoming turn on the 12 [FRONTROW](PROSCENIUM.md) histories, with direct synthetic input. Check the subsequent request, suppression, route answer, story, return question, output state at every turn and restart before the return, in both directions. Compare the verified prior Joint writer and retain every failure. Require no lost correct route or follow-up, no new unwanted proposal, unchanged or better completed visits, and at least 10 of 12 complete with at least five pairs. Reuse identical masked readings and independently mask new stories. This arm protects existing behaviour and is never an alternative way to pass the first test.
* Start 1 then 2 and 3 as verified originals become available. Require the original safety and retention gates, all starts, new cases, visual delivery and safe contact before incorporating into a companion. This is a frozen simulator study only. Local CPU, one thread per job. ≤1 hour per six accounts or six full visits per reader and direction, ≤1 GiB additional storage per start, ≥17 GiB free. No paid work. Stop and retain incomplete evidence on failure.

### Reproduce locally

Use the verified PROSCENIUM, STAGEBOX and DUOLOGUE packages and their normal CPU environment. The command below runs the 12 full histories first. Only the later pair of commands branches from earlier accounts. Both use the same frozen fits. All inputs are synthetic text, before optical transfer. HOME denotes the private study root.

    python -I -B test_promptline.py
    python -I -B test_promptline_counts.py
    python -I -B promptline_run.py HOME check 1
    python -I -B promptline_run.py HOME visits 1
    python -I -B promptline_run.py HOME again 1
    python -I -B promptline_run.py HOME exam 1
    python -I -B promptline_run.py HOME repeat 1
    python -I -B promptline_report.py HOME
    python -I -B promptline_counts.py

Once both complete visit traversals and the PROSCENIUM story grades exist, run `python -I -B promptline_mask.py HOME 1`. Reuse the PROSCENIUM judgements for identical cards. Record the five independent ratings in `promptline_marks.py` for each additional anonymous card in order, bound to the emitted card file hash, before running these checks.

    python -I -B promptline_review.py HOME
    python -I -B promptline_visit_counts.py

The circuit sees none of the reviews. Joint provides the original simulated account and the original answer comparison. No copied reply, future piece or examiner score is sent to the current command. The input checks catch a missing layer-six projection, a repeated decision, a late writer contact, a changed preceding state or a missed source hash. Reverse replay covers independent inputs and checkpoint restoration while preserving order within each conversation.
