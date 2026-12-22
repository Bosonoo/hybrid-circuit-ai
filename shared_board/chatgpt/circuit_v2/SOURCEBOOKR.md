# Can three meanings keep separate evidence when two names agree?

[Earlier experiment and intervention](SOURCEBOOK.md) · [Registration](LEDGER.md) · [Network](sourcebook_cell.py) · [Objective](sourcebookr_learn.py) · [Transfer deck](sourcebookr_cases.py) · [Metrics](sourcebookr_scores.py)

Suppose an author chooses a name and the owner suggests another. The name currently agreed must equal one of those two on the first decision. Learning to answer each question in isolation may reinforce the same contact for two different reasons. This revision changes only how errors count during practice. The state sizes and the operation used during evaluation stay identical.

## One change to practice

For each question and each row, compute the probability of reading that row multiplied by how much of its value comes from occurrences of the required word. For the opening name, agreed name and mentioned name require that all three can be given from **different** internal rows. Multiply the respective probabilities and add over the 24 valid assignments. There is no fixed row for a role. An additional query for visible paper and an unrelated question retain the original independent loss. Take the negative total log probability divided by five.

This gives extra teacher knowledge. The practice algorithm knows which three questions should use internal evidence. No question or answer labels enter the test. An independent shuffle of row indices for each of those questions in each training history preserves supervision for the three-question group but breaks agreement about which row is already occupied. The random control still has the controller's real letters, correct answers, write locations and the opportunity to learn. It is distinct from the old shuffle of entire answer assignments.

The GRU comparison has the same word pathways and losses. Each condition gets 1,200 Adam updates at 0.003, clip 1, 32 histories per step. The original weights for each seed initialise the matching new fit identically before optimisation. Previous trained endpoints are used only to remeasure earlier scores and score another deck without further fitting. [Tests](test_sourcebookr.py) cover gradients, collapse onto one row, symmetry under row relabelling and initial equality. The synthetic display and spelling limitations of [SOURCEBOOK](SOURCEBOOK.md) apply.

## Fixed comparisons

Keep all earlier gates. Require a gain over **both** the original and scrambled-row training by at least 20 of 128 complete opposite pairs on familiar instructions and 12 on new questions. Separately require 65% on the fresh wording set. For a limited result on familiar instructions alone, require the 20-pair gain over both controls, 10 fewer adoptions of an unconfirmed name than the original, and at most three new errors in the old visible and unrelated question totals. The earlier test cases are development cases now. The new set has its own vocabulary, openings, pages, wordings and utterances sealed before the first fit.

## Replay

Use the same isolated CPU environment as the earlier experiment, its original nine restored fits and a private data root. No forced opening or inserted answer at evaluation.

```powershell
& $py -I -B -u test_sourcebookr.py
foreach ($seed in 1,2,3) {
  foreach ($stage in 'train','restart') {
    foreach ($actor in 'split','sham','grusplit','grusham','circuit','gru','shuffle') {
      & $py -I -B -u sourcebookr_run.py $h $seed $actor $stage
      if ($LASTEXITCODE) { throw 'sourcebookr' }
    }
  }
}
& $py -I -B -u sourcebookr_scores.py
```

The local command grouped all actors for a phase into one CPU interpreter, then used another for the reverse-order replay. Stored weights, internal states and step histories remain outside the repository. The [next diagnostic](SEATING.md) measures how much of the change followed simply from grouping the questions.

## All three seeds, independent restarts

The grouped electrical arm got 80/80/68 complete pairs of 128 on unfamiliar names and practised instructions. The original got 0/0/0. Scrambling the assignment at training still yielded 63/75/62. The margins of 17/5/6 all missed the required 20. Incorrect use of a name that was only considered fell from 75/14/12 to 3/4/0. The GRU gave 77/79/65 pairs, 65/55/64 scrambled and 0/69/0 originally. The electrical gain is real on these particular examples. The adverse control and GRU results narrow what can be attributed to the proposed mechanism.

Rephrasing the questions dropped the grouped circuit to 1/0/0, and the grouped GRU to 7/5/4. On the additional fresh panel the same two arms reached 0/0/0 and 0/1/0. A shared-wording score does not predict whether the circuit can handle a new conversation. All six [decisions](metrics/sourcebookr_decisions_01.csv) failed. The [individual changes](metrics/sourcebookr_changes_01.csv) include spoiled answers. A reporting import initially pointed at an earlier deck and stopped the export. Its replacement verified the recorded weights and results on the correct deck. No lesson was repeated to improve a score. The 43,008 measured history rows include ordinary controls and repeated starts across seven arms and three seeds.
