# Can the same memory answer better with another moment to think?

[ROLLCALL](RECALL_TESTS.md) found a wide gap between recognising an answer and saying it without hints. One explanation is competition during recall. Another possibility is that the right relationship is already missing by the time the question arrives. TIDEMARK tests the first explanation at fixed weights.

## The intervention

The [large frozen RIVET](book_rivet.py) supplies an address, a signed matrix of 32 rows by 192 columns and a drive to the final recurrent layer. There is no new learned parameter. The intervention is active only during the assistant reply. No input is replayed. All cases leave the stored matrix unchanged during the reply. This uses the direct language interface, with the same printable vocabulary mask and greedy output throughout.

For drive `a` and conductances `W` use `u(x,b) = x / sqrt(b + sum(x²))`. Start at `q = u(a,.25)`. The ordinary return is `e = q W`. For each row compute `c = mean(row × e) / sqrt((.015 + mean(row²))(.015 + mean(e²)))`. The next address is

```
z = u(c × abs(c), .0025)
q_next = u(a + .40 × norm(a) × z, .25)
```

Here `norm(a)` is the Euclidean length. The fixed supply remains the original drive. Rows aligned with the return gain current. Negative alignments gain reverse current. A common denominator lets them compete. This design can reinforce the wrong answer. The [transition](tidemark_cell.py) uses only the last return to finish one ordinary step and then speak a single contact.

* **One** must reproduce the original model's complete replies, output confidences and state exactly. Charge the reverse product here as well. This is an instrumented baseline.
* **Four** repeats the competing read four times.
* **Adaptive** stops when moving to the proposed address would change the current address by at most .10 in Euclidean distance, or at four reads.
* **Shuffled** spends the adaptive allocation on another member of the same question batch. Rotate four places, then eight on the next contact, then repeat. No allocation comes from the same underlying problem. This control uses an experimenter's intervention. It is unavailable to a live companion.
* The two 5M references are the original RC and residual GRU without the signed matrix. They receive the same questions and cannot run the intervention. Zero reported matrix reads there means the matrix is absent. The main comparison is within a frozen 52M checkpoint.

Each history is independent. Each answer gets twelve opportunities, including stop. Completed replies are frozen. The instrument continues to compute and discard dummy outputs on those lanes. For the shifted control the number of forward and reverse return products matches on every **padded** tick. The count through each actual stop can differ. The [scorer](tidemark_scores.py) reports both totals. CPU wall time includes the rest of each reply step, bookkeeping and batch overhead. Fewer matrix reads do not necessarily mean lower latency.

## Evidence

The [cases](tidemark_cases.py) include the two earlier interruption sets, four opposite decisions about a correction and twelve unfinished openings. Each opening has one branch replacing an object and one discussing it. Ask independently about the name, occupation, first object and object for the next scene. A complete opening gets all eight. This measures reference to an unfinished work. A convincing ending and a new story require separate tests.

At least six additional fresh answers over both one and shuffled, no more than one original loss, at least the fixed-four fresh score, no more than 80% of its charged reads, at least two additional complete openings over one, at most one four-way set lost and no additional highly confident errors either on fresh questions or in aggregate. Require every seed. General recall also needs at least 20 of 24 correct per attribute. An incorrect response is highly confident when the first piece diverging from the reference spelling has probability at least .90. This diagnostic includes early stops. Greedy matches require a real stop and tolerate casing, whitespace and terminal punctuation as in QUARTERS.

Truth and alternative answers are absent from [the generation loop](tidemark_run.py). Four synthetic checks cover zero information, charges and exact replay, unchanged conductances and the two continuations. A smaller native control gets the same restart and visible-output checks. Measurements go in the ordinary V2 tables. No raw response or training passage is published.

## Replay

Use verified SPINDLE outputs on the private data root along with the ROLLCALL vocabulary. Set `$py` and `$h` as in [the setup guide](READING_ROOM.md).

```powershell
& $py -B -m unittest test_tidemark
& $py -I -B tidemark_cases.py $h
foreach ($a in 'bareballadlarge','barebriefbase','bareequalres') {
  foreach ($i in 1,2,3) { & $py -I -B -u tidemark_run.py $h $a $i }
}
& $py -I -B tidemark_scores.py
```

## Completed direct replies

The [72 panels](metrics/tidemark_panels.csv) cover nine original checkpoints. The same 432 requests are repeated per condition and seed. Entries show numbers correct by seed 1 / 2 / 3. There are 72 original questions, 72 new-word questions, 192 correction and restraint cases and 96 questions on unfinished scenes. See [pass lines](metrics/tidemark_decisions.csv) and [the breakdown by requested value](metrics/tidemark_attributes.csv).

| Method | Original | New | Edits | Unfinished |
|---|---|---|---|---|
| 52M once | 15 / 11 / 26 | 2 / 0 / 4 | 19 / 21 / 32 | 26 / 27 / 20 |
| 52M four | 5 / 7 / 21 | 1 / 0 / 0 | 14 / 9 / 22 | 24 / 24 / 19 |
| 52M adaptive | 5 / 9 / 21 | 1 / 0 / 0 | 15 / 12 / 26 | 24 / 25 / 19 |
| 52M rotated budget | 5 / 8 / 21 | 1 / 0 / 0 | 16 / 16 / 27 | 24 / 25 / 20 |
| 5M circuit | 7 / 10 / 11 | 0 / 0 / 0 | 0 / 0 / 6 | 6 / 11 / 7 |
| 5M GRU | 2 / 2 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 2 / 3 |

No route completed all four branches of even one edit group or all eight questions about a single unfinished story. Changing the timing of a fixed update gave no consistent benefit over spending the same amount of work on different questions. The adaptive intervention changed 24 / 14 / 13 replies out of 72 on the fresh sets. Highly confident fresh mistakes fell from 3 / 8 / 4 to 2 / 6 / 3. Across the four tasks combined, their count changed by −1 / −6 / +1. The expected general shortfall was right. The danger of more confident errors showed up on corrections in seeds 1 and 3, with no increase on the new words.

Each fixed-four trial used 20,736 padded reads. The adaptive trials used 11,031 / 11,356 / 11,768, or 53.2% / 54.8% / 56.8%. Exactly matched after shuffling, including dummy reads. The adaptive answers took 3,545 / 3,534 / 3,748 reads through the stops. Shuffled took 3,565 / 3,587 / 3,780. The totals of the four CPU reply timers were 56.8 / 56.8 / 60.5 seconds adaptive and 56.4 / 58.9 / 60.4 seconds fixed-four on a shared host. Do not claim a speedup. All 1,296 original 52M comparisons reproduced the native one-read mode. Every saved start was replayed. Direct replies only. This rules against this fixed-strength feedback during speech as a stand-alone repair.
