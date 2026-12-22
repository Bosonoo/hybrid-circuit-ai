# Can a small memory learn when a page is worth opening?

[TIMECOPY](TIMECOPY.md) · [Registration](LEDGER.md) · [Splits](sourcebook_cases.py) · [State](sourcebook_cell.py) · [Practice](sourcebook_learn.py) · [Free answers](sourcebook_exam.py) · [Tests](test_sourcebook.py)

When asked which name to use after a change, the first large writer in TIMECOPY was correct eight times out of eight when it could not check the file and zero times with the file available. An old draft can still answer other questions correctly. Try learning to make this choice by its consequences.

## Exact scope

Synthetic component experiment on word groups. One input is a previously acknowledged sentence with a name at the start. Here the simulator supplies that sentence. The owner then either adopts or considers a second name. Sometimes a prior change or one or more distractions intervene. Ask five independent questions from the same state. Return the original, the name currently agreed, the last suggested name, the one visible on the document, or defer to the ordinary writer on an unrelated question. A different page action exposes a second file in a paired trial.

The actor receives one complete visible word group at a time, distinguished as its own writing, the owner pane or an opened file. Text grouping and the leading-name convention are supplied. Only a voluntary file choice reveals its words during ordinary evaluation. There is no image recognition, physical hand, policy for the unrelated question, long writer or hidden stored transcript in this test. The factual questions never contain possible answers. All spelling is free from signed values, including the stop position. A correct guess without inspection earns zero on a visible-file question.

## What changes at a turn

Take up to 16 words and 40 currents per word. The first 32 are a deterministic signed code for the lower-cased word. Eight signals give case, length, punctuation, position and a presence flag. A shared three-word linear projection and tanh yield 16 currents per location, with a learned word competition for each of four anonymous rows and the immediately available file. The controller sees first, maximum and mean activity plus the source channel. Each bank value holds twelve sets of six signed currents. A 32-value RC controller updates from bounded equilibrium and positive conductance at each event. The resulting state has 320 persistent values. The GRU controller uses 24 values and shares the exact storage and sensing interface for 312 persistent values.

Given a proposed letter charge `a` and a write fraction `g` the update is `m' = m + g(a − m)`. Each question reads the earlier values with the new controller voltages. The available routes compete as memory, inspect or defer. On a memory answer the weighted sum of signed words is thresholded bit by bit. A file inspection has its own word competition. The questions in one battery branch independently. There is no proof that memory survives answering five questions in a row.

## Credit during practice

The target is the answer word, or an explicit defer label. Because the gates never read the stored letters, a linear projection can follow just the mass from each occurrence of that target in the history. This is equivalent to projecting addresses after all updates. The test checks the projection identity on arbitrary signed arrays. Training minimises the negative logarithm of total mass reaching the correct word or defer option. It uses a counterfactual file branch to assign credit. Only the learned decision opens a file at evaluation. The shuffled control permutes the five target assignments within each practice history. A repeated answer may make some shuffles harmless.

The electrical controller has 7,727 learned coefficients. The GRU comparison has 7,815. Same 1,200 Adam updates with 32 histories and five question branches per history, clip 1, rate 0.003. Every history is one half of an opposing pair. The three seeds vary the parameter initialisation and practice draw, with the same course across conditions within a seed. The task hash freezes all seven panels before any step. Practice prompts and artificial names are in the source. Each panel has 128 pairs from two opposing instructions using the same question set. Counts overlap by design. They are not independent readers.

|Panel|Held conditions|
|---|---|
|values|New names and opening lines with familiar instruction and question templates|
|ask|New questions in addition to new names and openings|
|both|Also unfamiliar forms of adoption and consideration|
|late|Four additional distracting comments, above the one in practice|
|cross|Matched word counts with competing present and negated clauses|
|revision|A previous genuine change before the latest message|
|timecopy|Earlier development wording, synthetic names and differing paper|

The primary unit requires **both opposite histories and all ten answers**. Other measures count correct current names, correct transfers across changed files, false inspections and failure to defer. Erase and exchange affect the four value rows alone. The remaining controller state stays intact. A file denial is an examiner intervention with no second choice. It cannot rescue an answer by giving a free second try.

## Reproduce

Use the project Python with NumPy and CPU PyTorch. No corpus or external service is needed. Set `$h` to a private output directory. Checkpoints stay under that root.

```powershell
& $py -I -B -u test_sourcebook.py
foreach ($seed in 1,2,3) {
  foreach ($phase in 'train','restart') {
    foreach ($kind in 'circuit','gru','shuffle') {
      & $py -I -B -u sourcebook_run.py $h $seed $kind $phase
      if ($LASTEXITCODE) { throw 'sourcebook' }
    }
  }
}
& $py -I -B -u sourcebook_scores.py
```

The local driver batches the three kinds in each interpreter, resetting the seed per fit. The fresh interpreter restores the saved weights, reverses panel order and requires identical free-answer indicators. The report reads the source hashes and retains every trajectory outcome, including failed fits. The study thresholds remain those in the ledger.

## Nine independently restored fits

Complete pairs out of 128 on each deck. One success needs ten free answers, including deferral where appropriate. The same artificial names recur across draws within each panel.

|Fit|New values|New asks|New accounts too|Four comments|Crossed order|Earlier change|Prior wording|
|---|---:|---:|---:|---:|---:|---:|---:|
|Circuit 1|0|3|0|0|0|0|0|
|Circuit 2|0|0|0|0|0|0|0|
|Circuit 3|0|0|0|0|0|0|0|
|GRU 1|0|0|0|0|0|0|0|
|GRU 2|69|1|0|0|0|0|1|
|GRU 3|0|0|0|0|0|0|0|
|Shuffled, each seed|0|0|0|0|0|0|0|

On the first panel the circuit got 147, 178 and 168 current agreements correct out of 256. On the 128 negative cases it adopted an unconfirmed suggestion 75, 14 and 12 times respectively. A smaller count of that one error can coexist with other failed answers. Every trained electrical and GRU fit got the visible and defer tests right on all 256 here. Those individual scores hide the failure to maintain separate meanings. All original gates fail. See [per-branch counts](metrics/sourcebook_summary_01.csv), [decisions](metrics/sourcebook_decisions_01.csv) and [learning curves](metrics/sourcebook_learning_01.csv).

## LEXSHIFT checks what the names look like to the controller

The signed values continue to spell the original novel names. Change the other currents on the display, using the synthetic name list to substitute a familiar lexical signature, length signal, both or a familiar opening frame. These are privileged interventions. Separately remove the random lexical code of any word outside practice. Raw trials must match the parent. The [implementation](lexshift_run.py) checks whether any single row independently decodes a target. This is sufficient for that spelling to be present. It does not tell us which row would be chosen or whether combinations could also recover it.

|After the opening, spelling present /256|Intact|Familiar identity|Familiar length|Familiar opening|All three|
|---|---:|---:|---:|---:|---:|
|Circuit 1|202|252|204|256|256|
|Circuit 2|158|216|158|252|256|
|Circuit 3|144|188|144|240|256|
|GRU 1|168|216|168|246|256|
|GRU 2|182|236|182|256|256|
|GRU 3|188|224|188|256|256|

The combined examiner intervention repaired the first deposit on this panel. I had expected more complete pairs. The circuit still got **0/128, 0/128 and 0/128**. GRU seed 2 rose from 69 to 128 with the privileged intervention, then got just one pair with unfamiliar questions. The strongest circuit result under that intervention was 14/128 on the new questions. The feasible mask earned no promotion. See [all controls](metrics/lexshift_summary_01.csv) and [matched pairs](metrics/lexshift_pairs_01.csv).

```powershell
& $py -I -B -u test_lexshift.py
foreach ($seed in 1,2,3) {
    & $py -I -B -u lexshift_run.py $h $seed first
    & $py -I -B -u lexshift_run.py $h $seed restore
}
& $py -I -B -u lexshift_scores.py
```

The next test is [separating competing reads during practice](SOURCEBOOKR.md).
