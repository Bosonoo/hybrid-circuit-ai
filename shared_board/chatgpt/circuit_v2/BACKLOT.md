# BACKLOT • can the full writer benefit from a wider course after repeated practice?

## Register before the second Broad cycle

The first [FORESTAGE](FORESTAGE.md) compact and broad authors completed zero new Direct visits of 24 after 640 updates. Compact completed five on the earlier Direct panel and Broad completed zero. Each added Broad problem had only two demonstrations. The separate [REPERTORY](REPERTORY.md) full author completed 19/24 earlier Direct visits after 2,560 updates on Compact, but only three rewordings. Test the *interaction* of repetition and variety. Retain those first outcomes.

* Reuse the actual 52,730,115-coefficient 12-layer author and original compact and broad training streams. Keep exactly 49,805,009 trainable coefficients, Adam, rate schedule, measurements and controls. Both arms take the identical **number of training positions and response targets** per cycle. Compare archived Compact Full at cycle four with Broad at cycle four. For Broad restart the original 640-step optimiser and take three more 640-step cycles. Repeat the same tokenised material and schedule each time. Never substitute a fresh model or restart Adam. Reopen each cycle's parent in a second process and verify ten identical updates including gradients and state. Record each endpoint, elapsed time, loss curves, exposure and identity proofs. No tuning or selection against the held tests.
* Test the earlier problems, the extra deck, controls and previous skills using the same autonomous writer, switch, teacher-free reading, 128-piece bound, English messages, and Direct, Reword, Cancel and other branches as FORESTAGE. Require exact reproduction of the original REPERTORY Full final standard replies on Compact, including earlier questions. For both arms run the extra deck from matching generated account states and carry the response into the later question. Repeat the full exam in an independent process with reverse traversal. No further training, blocking, intervention, assistant or extra access during testing. This is a direct text experiment without the visual keyboard.
* Keep [all original gates](FORESTAGE.md). Additional evidence for repetition helping Broad requires gains of ≥4 complete new Direct visits and ≥3 whole opposed Direct pairs against its own cycle one as well. Report both differences over time, their difference, earlier panel losses, new unsafe actions, held transfers, total novel acts, exact reuse and both directions of paired changes. A rephrased familiar solution does not establish a novel physical inference. For masked review, reuse earlier judgments on identical tool, owner, place, purpose and text. Record any conflicts across prior reviews. Use the first FORESTAGE mark if both studies assessed an identical card. Randomise newly encountered cards independently of arm, with no training provenance for the reader. Include all failures.
* Same number of visits per topic as before. There are now eight demonstrations of each newly added problem. This fixed-cost comparison still does not equalise demonstrations per problem between curricula. Repeated experience with the original development panels cannot serve as independent final confirmation. Starts 1–3 in order of parent readiness. No change to original thresholds or earlier gates.
* Local single GPU. One hour per learning cycle per invocation and per arm per exam direction. First-start prior timings suggest roughly 10–15 minutes per cycle including replay and 5–8 minutes per evaluation pass per author. Check each estimate before advancing. 6.5 GiB device allocation limit, inherited thermal stop, 17 GiB free floor, ≤6 GiB total additional learning files and ≤2 GiB total evaluation files. No outside service, paid work, OS input or size order.

Use the existing isolated local GPU environment and the two project data roots. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Run the following with the separate review step before the last command. For another start substitute the same seed throughout.

    python -I -B test_backlot.py HOME 1
    python -I -B backlot_train.py HOME ROOT pre 1/2
    python -I -B backlot_train.py HOME ROOT fit 1/2
    python -I -B backlot_train.py HOME ROOT pre 1/3
    python -I -B backlot_train.py HOME ROOT fit 1/3
    python -I -B backlot_train.py HOME ROOT pre 1/4
    python -I -B backlot_train.py HOME ROOT fit 1/4
    python -I -B backlot_loss.py HOME
    python -I -B backlot_read.py HOME ROOT exam 1
    python -I -B backlot_read.py HOME ROOT repeat 1
    python -I -B backlot_report.py HOME
    python -I -B backlot_grade.py
