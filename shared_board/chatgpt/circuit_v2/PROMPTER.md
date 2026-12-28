# PROMPTER • can a local interaction stay with the right clause?

## Before new fitting

On the first HELMSMAN start, a second sweep scored just one of 72 complete command quartets. The plain Balanced fit scored two. On the second start neither the later nor earlier instruction was learned consistently even on moving practice blocks. A longer course might help. First isolate the geometry of communication with **the same exposure**, then consider longer learning on the same fixed cases. [CUEFRAME](CUEFRAME.md) separately compares endpoints on practice and transfer. No change to those studies.

In "A sign says go. I say stop." the sign and go belong together, and the owner and stop belong together. The same words can call for action when the quoted commands are exchanged. The earlier directional product uses a declining distance weight regardless of punctuation. A nearby word from another sentence can win over a distant word from the same sentence. The observed line already contains punctuation currents. No role IDs, hand labels, text rules or owner flags are added.

### One change to the same contact

Retain all HELMSMAN Balanced materials, states, fitted parents, sweeps, weights, initialisation and loss. Use the same 7,047 learnable coefficients. For the interacting channels a and b, use the same local product of each with the other after forward or reverse propagation. In training and evaluation change only the matrix over positions used by that propagation. No additional teacher.

* **Original** uses the actual frozen Balanced fit. Check against both its earlier receipts and its end-of-training predictions in CUEFRAME.
* **Close** cuts the interaction at a visible period, exclamation or question mark. A terminal word still belongs to its own preceding phrase. Use the ordinary coefficient 0.25 × 0.75 raised to the intervening word count on each surviving directed edge. Padding contributes nothing.
* **Shift** is the same truncation after moving the boundary current two word sites earlier, with circular rotation over the actual words. Preserve the number of markers. This controls for a general loss of context. It is not a new text rule. Use the same displacement for every line.
* **Level** uses the true boundary but spreads the surviving interaction uniformly over earlier sites. Preserve each destination's total forward gain. The backward sweep is exactly the transpose. Neither variant cuts the other ordinary language contacts.
* Disable the new pattern on the already fitted Close and Level weights to test reliance on it. Confirm that cutting an unmodified model has no effect. Keep all routes, prefix restraints, old habits, quoted instructions, held message forms and new duties of HELMSMAN, plus the four frozen wording contrasts and the full post-training practice test from CUEFRAME.

### Comparison

Use starts 1, 2, 3. Measure 1,024 actual Adam updates at .004, clip 1, 96 choices per update, 8 passes over the same 128 packets. Same opening memories and per-packet practice labels on each matched start. Use the original ordered outputs as a replay check. Require verified 100-update restart and ten identical subsequent updates with optimizer, and fresh reverse-order evaluation. Report actual exposure and time. Older reference fits are read-only. Keep all incomplete attempts visible.

1. The primary comparison is Close against Original and Shift. Require ≥128 additional exact practice quartets of 1,024 versus each, and ≥12 extra of the 72 unseen quartets versus each. Require at least eight of the additional unseen successes lost on the cut. Report repairs and spoils separately. A change confined to practice, or a tied displaced control, cannot establish transferable clause selection. Level tests propagation distance separately. Require ≥8 more unseen than Close and ≥8 more than its own cut.
2. Retain the original absolute HELMSMAN criteria. Also require no increase in proposed responses on previously quiet negatives and at most two lost mixed groups versus Original. Do not count a correct permission as a completed visit. There are no newly sampled final tests or live devices here. The four new contrasts are development probes on the existing histories.
3. Local CPU, at most one hour per fitting or evaluation phase per start. Keep one thread and at least 17 GiB free. Cap new private outputs at two GiB. No rental or external data.

### Local replay

    python -I -B prompter_cell.py
    python -I -B prompter_fit.py HOME ROOT pre 1
    python -I -B prompter_fit.py HOME ROOT fit 1
    python -I -B prompter_run.py HOME ROOT exam 1
    python -I -B prompter_run.py HOME ROOT repeat 1
    python -I -B prompter_report.py HOME
    python -I -B prompter_counts.py

Proceed after HELMSMAN and CUEFRAME on the same start. Use the same home and measurement root. Repeat on starts 2 and 3. In the paired safety comparison keep the count of new losses visible even if repairs offset them.
