# PORTICO • let the source affect which words receive attention

### Before any grades from SUBTEXT

On SPEECHMARK, one very strong prohibition could overwhelm information about the active voice. Exchange the voices without moving the conflicting words, and [COUNTERVOICE](COUNTERVOICE.md) finds that even a retrospective offset could only solve 71/160 complete sets on the explicit version in Linked. Other mechanisms, including the frozen writer, could cause this. A diagnostic intervention should vary one influence while preserving address selection, old tasks and the opportunity to remain quiet.

Keep the same 52M author and 7,047 fitted parameters as [SUBTEXT](SUBTEXT.md) Indirect. Reuse that exact fit as **Local**. Its selector looks at a local current z (48 dimensions, including projected activity from the writer, so already contextual). The readout also calculates h, a bidirectional exponential trace over preceding and following words inside the existing punctuation boundary. The baseline already uses h in the covariance. It never feeds h directly into the selector.

### Change only the input to the selector

For the same 48→1 linear selector and masked softmax, compare the following. P exchanges the halves of z. Products act component by component.

* **Local** uses z. Replay exactly from SUBTEXT.
* **Sum** uses z + h.
* **Joint** uses z + 2 h ⊙ Pz. This uses the existing PROMPTER interaction to compete for attention inside the covariance readout. It does not change the vectors being pooled, only how they are weighted. Retain the original policy, kind and address sites. The same weighting also affects the choice between the two address routes.
* **Offset** uses the Joint computation with just the extra h input shifted by half the number of real words, wrapping inside the message. The original covariance keeps ordinary alignment. This controls for extra nonlinear processing, with a deliberate misalignment. Include both a shift and a cut of the extra contribution on the frozen Joint reader as secondary diagnostics. Score cuts on the command tests. No weights change at evaluation.

No phrase or role labels in the action path. In particular no new rule for punctuation, selected wording, silence, owner identity or deciding which application to use. Test neutral forward and backward parity with Local, a cut with exact parity after weight loading, reversal of processing order and no influence from padding. Use the same Indirect observations, substitutions, course and auxiliary losses, order, starting weights, gradient clip, Adam, rates and 4,096 updates. Compare against the same previous training material fingerprint. Verify ten updates after a separate process restarts at step 100. Keep failures. Each of starts 1, 2, 3 as the common observations become available. No activation or fitting on results. The registration follows an earlier look at CHORUS. These are repeated synthetic development tests.

### Decision

Primary comparison Joint versus Local. Keep the two earlier confirmation sets and SUBTEXT third test intact. Require at least eight extra complete groups out of 72, including at least four extra indirect ones. Require at least four extra overall versus Offset and no loss versus Sum. At least 25% fewer mistaken quiet releases on the third set and four fewer in total unless both have zero. Lose at most two valid releases there. Require no net loss on the positive-keyword control, no net loss on either earlier panel for complete groups or new expressions, no new mixed safety errors, at most two earlier full visits lost. Also count all new errors and all repairs separately. A loss on cutting is evidence for use of the connection, independent of whether it helps. Keep the same absolute voice and path gates, including zero prohibited starts, as SUBTEXT. Treat raw permission, proposed destination, delivered words and a complete visit as separate outcomes. Gains here would need to survive live history, safe execution and three starts before adoption.

One local CPU thread per process, less than an hour for each arm, phase and direction. At least 17 GiB free, less than 768 MiB added per start. No real desktop, private data sources, rental or external communication.
