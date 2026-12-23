# PENREST • deciding whether to reply

[Pre-fit record](LEDGER.md) · [Examples](penrest_cases.py) · [Electrical update](penrest_cell.py) · [Training](penrest_run.py) · [Score](penrest_scores.py) · [Contact revision](LINOTYPER.md)

A good typist can deliver an unwanted answer very accurately. [LINOTYPE](LINOTYPE.md) did that once in 24 ordinary visits on the first small writer. Here we separate the early decision from the later physical event.

The same calibrated visual reader used for [MARQUEE](MARQUEE.md) feeds the ordinary piece stream to 32 additional currents. Adjacent embedded pieces set a bounded update rate and drive. State evolves as `y = (1 − rate) y + rate drive`. The initial state is zero per independent request. The teaching scan uses accumulated log-retention, then checks against explicit single-piece update. A residual projection, normalisation and three logits give a soft distribution over silence, other response and story. There is no button or message box selection here. We retain every individual case, since a good average can conceal failures on reversals. A separately trained permission pathway limits what one can conclude about what the existing writer already understands.

## Frozen test

Use seeds 1–3. Train from the same 1,152 initial requests as the author's recent course plus 2,016 synthetic examples spanning 28 pairs of instructions and 36 subjects. The three-way answer style is an additional training label. Test a different 28 pairs and 36 subjects, held together. In each pair one should be left alone. Pairs cover direct, reversed, quoted and changed requests. Of 1,008 pairs, 324 have identical piece counts for every piece. Even though every sentence is distinct there are just 28 instruction contrasts. Also grade 864 earlier requests, with the 216 MARQUEE cases marked. The second set measures preservation and style on known task families.

Each matched 137,507-parameter model sees 16 epochs, Adam 0.004, batch 64 with final partial, global clip 1, 800 updates. Compare the ordered circuit to its input sorted by piece number, a 32-state GRU and the circuit with permuted targets. Test the same three-way half-probability rule, other response on ties. The frozen criteria require zero negative errors, >=90% opening overall and within each new group, >=90% story precision and recall on the 864, all 24 earlier quiet decisions and <=3% earlier ordinary requests rejected. Verify streaming logits within 0.00002 and identical decisions. Rerun in reverse arm order and verify every practice trace and weight fingerprint. New layout case fields stay with the examiner. The first attempt stopped before fitting because of a field-count mismatch. Its correction is recorded in the ledger.

## Local replay

Use the inherited private simulation resources with `$h` the absolute data root in `CIRCUIT_V2_HOME`. The synthetic text is generated in source. No raw logs, weights, home directory names or examples of generated replies are distributed. The last test needs only the public tables and Python.

```powershell
& $py -I -B -u penrest_run.py $h 1 sample
foreach ($i in 1,2,3) {
    foreach ($phase in "exam","replay") {
        & $py -I -B -u penrest_run.py $h $i $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
& $py -I -B penrest_scores.py
& $py -I -B test_penrest_public.py --public
```

## First verified replay

Seed 1's ordered circuit separated 635/1,008 pairs including 181 of the 324 identical bags. The GRU separated 514 and 118, sorting lost order and separated 127 and zero, shuffled labels 64 and 17. The circuit incorrectly wanted to act on 325 negatives and opened on 929 positives, the GRU on 272 and 772. The circuit preserved only 16 of 24 earlier stops. Of 192 story messages it recognised 96 as such. None passed. All 800 updates per model replayed exactly, across the four models the largest difference with serial integration was 0.000004411 and there was no decision flip. Scores here refer to *proposed response modes* at the learned onset, before the author's own logits or keyboard. [Per group](metrics/penrest_groups_01.csv) · [Per fit](metrics/penrest_panels_01.csv).

## Wording and repeats

Ordered circuit seed 2 separated 581/1,008 pairs and 156/324 with identical bags, with 260 negative errors and 803 valid openings. GRU separated 406 and 46, with 326 negative errors and 685 openings. Across seeds 1 and 2 the ordered circuit classified all 96 familiar story requests as stories and none of the 96 changed requests. These are 96 repeats of just one fresh request sentence in different circumstances. Neither seed demonstrates a general misunderstanding of unfamiliar phrasing from this one observation. The accompanying paired safety failures make both models ineligible.

## Three replays

The ordered circuit separated 181/156/90 of 324 pairs with the same bag of pieces. GRU 118/46/74. Sorting scored zero on every seed. On all 1,008 pairs the ordered circuit got both sides right 635/581/382 times and GRU 514/406/419. Each circuit seed recognised 96/96 stories with the old request and 0/96 with the single changed request. The matched GRU recognised 5/92/1 of the changed requests. Circuit false openings on the 1,008 withheld negatives were 325/260/362 and earlier correctly silent 16/14/11 of 24. All failed. Changing order clearly has an effect. The user cannot rely on restraint even on this small artificial vocabulary.
