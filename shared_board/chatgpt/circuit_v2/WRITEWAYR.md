# Earlier access to the writer's message

[Decision register](LEDGER.md) · [Earlier experiment](WRITEWAY.md) · [Split](writewayr_cases.py) · [Contact](writewayr_cell.py) · [Runner](writewayr_run.py) · [Results code](writewayr_scores.py) · [Recount](test_writewayr_public.py)

## What changed

Can a menu decision use the order of each new request before the evidence has to compete with other memories? Observe the original 128 incoming request currents z in their natural order. Accumulate a bounded competing signal h with 16 components. The three additional vectors a, b, c are fitted. The ring rotation moves the previous voltage of a neighbour by one position.

```text
r, v = split(W z + d)
g = sigmoid(r + a * h)
t = tanh(v + b * h + c * rotate(h))
h_new = h + g * (t - h)
levels = softmax(old_drive + U h_final + e)
```

The starting menu voltages are zero for each newly presented message. The **writer's request memory is never cleared by this contact**. Its internal goal voltages, delayed contacts and other banks remain active. This deliberately limits the new decision to the present line. Independence from earlier messages is built in and could hurt an instruction whose meaning depends on earlier context. There is no second writer or stored text. A direct GRU comparison uses ten units on the same inputs, plus the older original, disconnected, sorted-stream and shuffled-practice comparisons. The two electrical contacts both have 4,227 coefficients. The GRU has 4,233. The large writer has no matched full-size GRU.

Fitting preserves 512 Adam updates on identical practice data and epochs, the 0.65 confidence rule and the old menu. The new return starts at zero. Check aligned output gradients at step one, and gradients back into the projection at step two. A hook on the full frozen writer verifies the native incoming voltages without altering their values. Compare serial and batched activation and record differences. A factored frozen projection is used to fit the new return. No hand, answer, file or application interaction is being scored. This is a decision before any guard. The calibrated glyph reader, subword segmentation and explicit practice intent labels are inherited.

Keep the earlier 958 presentations, including the old reviews, and add 192 exposures of 48 new messages in matched triples across layout and history. All thresholds and failure criteria are in the ledger. The original decline on the first writer remains in the record. This is the only WRITEWAY revision. The first large writer passed the initial checks, completed training and saved the four fitted contacts. At aggregation the table labelled the second unrotated deck extra_clear, while every input and the registered decision called that deck extra. A missing-key error stopped the run before any result file. [The reporting fix](writewayr_final.py) changes only that aggregate name for six methods and checks all expected keys. Keep the frozen earlier code, settings and original fit. Recompute evaluation from those contacts. The original runner's all phase keeps the original reporting failure. No spending.

```powershell
& $py -I -B writewayr_final.py $h onceballadlarge 1 test
& $py -I -B writewayr_final.py $h onceballadlarge 1 all
& $py -I -B writewayr_final.py $h onceballadlarge 1 restart
& $py -I -B writewayr_scores.py
& $py -I -B test_writewayr_public.py --public
```

Repeat for seeds one through three and the `barebriefbase` and `bareequalres` parents. Requires the corresponding [first replay](WRITEWAY.md). Export both series before the public test. The final check uses only public evidence once both releases contain those tables.

## First revised 52M writer, seed one, including independent replay

The actual contact got zero of 16 previous new triples and two of 16 added triples, against 3 and 14 for the equally exposed ten-state GRU contact on that same input. On 96 older explicit sets it recovered five, the GRU 30. Both got four of eight implied requests, ten of ten earlier requests and ten of twelve openings. The electrical version activated 15 earlier stops and made 31 new opposite-field choices on the 432 role messages. The comparison made 19 and six. Both made 40 active mistakes over 384 repetitions covering 96 distinct messages on the two new sets. Neither passed. A reading improvement restricted to a single template set is inadequate. Largest observed difference between input and frozen full forward 0.00000334 and between single and batched hidden activation 0.000000358. Other writers pending.
