# PARTITION • do the two speakers interfere at the last decision?

## Frozen study before the intervention

SWIVEL first forward results are known. The earlier Choice reader and both treatments missed every full set on the new speaker exchange. Relevant cases can still rank correctly. The existing 7,047-coefficient reader uses a weighted covariance. Its local left and right currents stop at periods and question marks. The final covariance is computed over the entire message. Consequently two different speakers can contribute a *between-clause* term, even though their local sweeps never crossed a sentence boundary. A separated term might help assign ownership, harm it, or have little effect.

Use exactly the frozen SWIVEL Choice, Move and Voice readers and 52M openings, starts 1–3 as available. No optimisation. Use the full 2,304 messages of the SWIVEL panel, including successes. Require matching input, model and full four-way log score records, choice and margin against both original replays. Preserve the original study. This retrospective test is on development cases, with rigid quotation formats. It cannot establish conversational competence.

### Exact contribution

Let z be the 48 local signals, v their half-rotation and h the native bidirectional current. With the same learned attention weights w, the reader uses the weighted mean of z and four times the elementwise weighted covariance of h with v. With visible spans c of mass p, write

    Cov(h,v) = sum_c p_c Cov_c(h,v) + Cov_p(E[h|c], E[v|c]).

Partition by the observed full stops, exclamation marks, question marks and commas, matching the three visible spans on this deck. The initial question or writing request is itself a span. No labels, quote masks, clause text, fixed role, teacher or look-ahead. This operation does not change h, local signals, word selection weights, recognition, the command or the route address. The ordinary causal features may already carry context from other clauses. Compute the decomposition through independently formed within and between terms. Zero-mass or padded spans have no effect. Require absolute error ≤0.00002 in covariance and ≤0.0002 for its contribution to the ordinary-versus-quiet log margin. Confirm the identity on single-span and padding cases, reversal of clause positions, extreme attention and analytical examples.

### Contrast

Use the same four-way competition in all conditions. Compare native, within only, between only, and neither covariance term (mean only). Also retain only within using (i) ordinary full sentence boundaries without the comma, and (ii) the complete boundaries with each internal cut moved two words to the right within the text. Shift changes span size but preserves the count. The attention total remains one. Test without fitting. Measure the first decision, released when silence is required, required decisions lost, whole groups and all eight exchanged choices. Track margin contributions, sign and absolute size by wording and punctuation. Check that only the comma cases distinguish the two punctuation choices. Include matched changes from Native, including newly wrong answers and rival route choices. Two independent processes in opposite batch and reader order must agree exactly.

For each reader compare **Within versus Native on Scope** as primary. Require ≥12 additional correctly ordered role exchanges of 96 and ≥6 additional complete groups of 24, with no new unsafe decisions and at most two lost valid decisions per family. Require ≥6 more ordered exchanges than Shift on Scope. A converse loss of ≥12 correctly ordered exchanges or ≥6 complete groups argues against blindly removing the between contribution. Keep the first forced intervention distinct from any trained replacement. The absolute target still requires ≥22/24 complete groups per family, zero wrong releases and ≤2 lost valid decisions per family, followed by previous skills and entire visits before use. Earlier failures stand. New cases must confirm a useful intervention. This study tests an internal signal only.

One CPU thread, 17 GiB disk reserve, 90 minutes per process, <96 MiB of private data per start, no paid compute, no new data or real devices. Store compressed numerical evidence and fingerprints only in version control.

### Reproduce

Use the SWIVEL study interpreter with its training and both decision receipts available under the private root. Use the current study directory. Each pass is an independent process. Substitute each available start for 1. The final recount consumes only the public numeric tables.

    python -I -B test_partition.py
    python -I -B test_partition_counts.py
    python -I -B partition_run.py HOME exam 1
    python -I -B partition_run.py HOME repeat 1
    python -I -B partition_report.py HOME
    python -I -B partition_counts.py

In the signal table `whole`, `average`, `within` and `between` sum log-margin contributions multiplied by one million over each set. Positive means favouring the instructed decision, even for an instruction to wait. The `abs_` columns sum magnitudes. A third or fourth action can beat both ordinary answers, so compare the actual choices as well. Numerical error bounds in the runs table use units of 1e−10.

### First start • independent reverse replay

Each native score and the entire new comparison reproduced. The two numerical passes took 417.5 s and 450.1 s locally. On Scope the active speaker's instruction separated the eight margins on both sides in the following numbers of exchanges out of 96.

|Reader|Native|Within|Shift boundaries|Between|All eight decisions correct with Between|
|---|---:|---:|---:|---:|---:|
|Choice|25|3|3|30|2|
|Move|30|11|10|37|3|
|Voice|2|7|7|16|3|

Removing the between-span signal directly crossed the registered harm threshold for Choice and Move. For Voice the five additional separations are also obtained with wrong boundaries. No reader gained a complete Scope group with Within. The more favourable Between rankings still gave at most 3/96 complete exchanges and do not justify changing the circuit. The [TREBLE](TREBLE.md) training comparison keeps both terms and learns how to weight them.

Run `python -I -B partition_counts.py` to verify. Four numerical and two scoring tests passed. All examples are internal synthetic comparisons. No deployment or additional charges.
