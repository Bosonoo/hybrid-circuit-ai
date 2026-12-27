# BOBBIN • can the object change the event before the person uses it?

## Frozen at 2026-12-27 05:50:36 UTC

BROCADE is already able to bring three contacts into a response. In the first Coupled exam it gave 46/48 familiar stories the right actor, item and place but only 4/48 passed the action and outcome screen. A rope appeared in a dancing lesson. This study was planned after seeing the first paired result. Treat all the repeated BROCADE panels as development. No broader claim about new prose from reused scenarios.

### One change

Give the selected object's own current an entrance into the final recurrent layer while deciding what to say. Keep the previous copy mechanism. A 64-unit linear transformation of the first five item pieces (five × 32) goes through tanh and a second linear transformation with 640 outputs and tanh. Both matrices are bias free. Multiply input by sqrt(32). Initialise the second matrix to zero. Add this current at 0.75 times the RMS of the voltage entering layer 12. Earlier activity, word prediction, RIVET, answers, follow-up and final press of stop remain live. No test-time event table, action correction, teacher words or readout chosen by the host.

Two training arms. Focus uses the individual word current that already competes for lexical output. Field uses all alphabetic words of the current question with equal weights, normalised per symbol position after averaging. Both have the same architecture. Both know the earlier spelling and address lesson. The whole question may be sufficient. Early access is tested against the already registered BROCADE Coupled with no such entrance. Match every lesson, label, initial common parameter, objective, clip, schedule, precision and reply limit. The extra projection adds 51,200 parameters, trained with the same schedule as the relay. Total 52,605,371. Of these 4,665,499 can move. The 64 activations and 640 resulting inputs are computed from the existing contact at a turn boundary. There are still 44,581 values carried across replies. A learned continuous current starts at the assistant marker. It stays on through each emitted lexical symbol including the tick predicting stop. It is off on stop itself, on new owner input and on padding. The response channel and the start of a fresh message are known. The code must recover the active mask from the actual input sequence without using any label.

### Frozen design

Use the three OPEN starts, 640 updates of eight histories each, batch order and held exams as registered in BROCADE. Field and Focus share the new random seed 306477 + start. Check zero-effect parity, active transaction boundaries, exact unchanged-prefix outputs when only later contacts change, finite gradients including evidence propagation after the first update, and original source hashes. Check 100 then exact 101–110 in a new process. Run the same 192 old visits, all free answer branches and a reverse-order replay including a numerical restore, no steering. Preserve every miss. Same local limits as BROCADE, up to 1 GiB additional active data for the pair across all starts, no rental.

On Familiar and Values stories alone, intervene only in the new inlet from the same branch point. Cut zeros this inlet. Sham clones it. Pulse uses it at the assistant marker only. Switch recomputes this inlet from the question about the other visible item, preserving the actual prefix, query, final spelling contacts and other state. Apply throughout the switched reply. This is an examiner intervention. No donor output is supplied. A change in the ordinary noun alone does not count as adopting the donor problem. Count exact complete clauses for the obstacle from a practice situation anywhere in the reply, independent of the name or object. Keep unclassifiable and conflicting cases as misses. Use the previous lexical event screen separately. Count repairs and spoiled cases against both matched controls. Report all cases including unknown new goals and copying.

### Pass lines

A local mechanism lead requires ≥24/48 Familiar passing stories per start, ≥12 net above the matched BROCADE Coupled, at most 3 fewer paired facts, no new utterances on silent cases, ≥12 lost stories with Cut, unchanged Sham, and ≥12 net more unique donor obstacles on Switch than on normal. Pulse is diagnostic only. A claim for selecting the object over whole-line input needs ≥6 net gains against Field on every start. Apply the same criteria separately to Values. A gain here is a course-specific result. The complete candidate still needs the original BROCADE absolute gates on every panel, independent wording and new goals, earlier families within two percentage points each, no negative proposals or delivered speech and sequential testing. No release based on story scores alone. No large pretrained GRU matching these starts is available. No evidence for general electrical superiority is sought.

Prediction. Focus ≥24 on Familiar for at least two starts. I expect a larger effect than Field on at least two starts, fewer than 12 on changed goals per start, and failure to preserve earlier conversation. I expect at least one Pulse result below the sustained result. Exact practice-sentence reuse may rise. This cannot establish creative storytelling.

### Checks and commands

The untrained local CPU checks passed with the assistant mask derived only from past inputs. The original logits survived the zero coupling exactly. A changed input altered the first eligible output with no effect on preceding pieces. No gradient reached a later turn from the inspected middle response. The largest full sequence vs single-tick logit difference on that sample was 0.00000573. All 1,152 tests of the obstacle recogniser passed including an unrelated sentence and a story containing both obstacles. These checks do not measure writing ability.

Use the same deterministic environment, private INPUTS and TRIALS as BROCADE. Replace N with each start. Keep both arms. The paired BROCADE report for that start must already be present. The public recount needs only Python and the measurement tables.

    python -I -B test_bobbin.py
    python -I -B bobbin_train.py INPUTS TRIALS check N
    python -I -B bobbin_train.py INPUTS TRIALS pre N/focus N/field
    python -I -B bobbin_train.py INPUTS TRIALS fit N/focus N/field
    python -I -B bobbin_read.py INPUTS TRIALS exam N/focus N/field
    python -I -B bobbin_read.py INPUTS TRIALS repeat N/focus N/field
    python -I -B bobbin_report.py INPUTS TRIALS report
    python -I -B bobbin_counts.py

### Optional local storage layout

A slow removable drive increased the cost of reading the same small checkpoints each time a Python process starts. Before training I ran `python -I -B active_inputs.py INPUTS TRIALS`. It compared 36 files totalling 6,734,532 bytes and recorded SHA-256 a135548d87269f22753c354aa6d429d5af92bda17159a9782b94bf12d265594a for the compact receipt. The original trials remain intact. For subsequent BOBBIN, CHANGEOVER and CROSSWEAVE commands the TRIALS argument can be INPUTS/v2inlet27. The loader still checks the original training tape and hashes. Code and held prompts are outside the mirror.

## Reproduction and first start

Use exactly the BROCADE inputs and deterministic environment. In this example N expands to the selected start. The training code checks the original hash and restarts from 100. The read code preserves the previous state when branching, replays all cases in reverse and restores a saved state in the repeat process. The compact [input copy](active_inputs.py) can serve as TRIALS. It checks all 36 files against the original TRIALS tree.

    python -I -B test_bobbin.py
    python -I -B bobbin_train.py INPUTS TRIALS check N
    python -I -B bobbin_train.py INPUTS TRIALS pre N/focus N/field
    python -I -B bobbin_train.py INPUTS TRIALS fit N/focus N/field
    python -I -B bobbin_read.py INPUTS TRIALS exam N/focus N/field
    python -I -B bobbin_read.py INPUTS TRIALS repeat N/focus N/field
    python -I -B bobbin_report.py INPUTS TRIALS report
    python -I -B bobbin_counts.py
    python -I -B pinpoint.py INPUTS
    python -I -B threadcount.py INPUTS
    python -I -B mixing_reading.py INPUTS earlier input

Both arms on start 1 repeated exactly. Focus got 38 Familiar stories against 1 for Field and 4 for BROCADE Coupled. Cut and Pulse each lost all 38. The donor problem appeared in 28 Switch stories versus 3 ordinary ones. The signal can alter the opening before the instrument is named. Both fact answers were correct in 48/48, and 36 passed all assessed branches, grouped as 7/12 successful quartets. This misses the required eight. Earlier visits dropped from 25 to 12, and it rarely answered when first spoken to. Values scored 14/48 Focus stories. No overall pass.

The sentence check overstates success. A passing story described a dancing problem then tied and pulled a rope. Exact overlap with a matching lesson was present in 33/48 openings, 26 problem and result pairs and 21 entire central triples with the expected person and instrument. One hundred fifty-two of 234 sentences matched the training set and 147 matched the adjacent start's practice set. No complete story duplicated its own practice story word for word. This does not imply originality. The three Goal passes are three versions of a lamp story, all beginning with the old letter problem. [STORYFORK](STORYFORK.md) asks the circuit to distinguish which situation is wanted.

[Paired story measures](metrics/bobbin_summary_001.csv) · [Inlet interventions](metrics/bobbin_effects_001.csv) · [Earlier answers](metrics/bobbin_retention_001.csv) · [Local mechanism decisions](metrics/bobbin_decision_001.csv) · [Exposure and time](metrics/bobbin_runs_001.csv) · [Exact lesson reuse](metrics/threadcount_summary_001.csv)

## Three starts • 27 December

All six restarts and second examinations matched. Each entry lists starts 1 / 2 / 3. The same 48 histories per start are reused between conditions. Goal reuses Familiar's short questions exactly. Only the story request changes.

| Question set | Focus stories | Field stories | Focus paired facts | Focus all branches |
| --- | --- | --- | --- | --- |
| Familiar, 48 | 38 / 28 / 33 | 1 / 4 / 2 | 48 / 48 / 48 | 36 / 26 / 31 |
| Wording, 48 | 13 / 7 / 5 | 0 / 0 / 2 | 16 / 3 / 19 | 2 / 0 / 2 |
| Values, 48 | 14 / 7 / 25 | 1 / 4 / 3 | 27 / 25 / 34 | 9 / 2 / 15 |
| Updates, 96 | 51 / 12 / 21 | 6 / 6 / 3 | 53 / 32 / 33 | 11 / 7 / 5 |
| Goal, 48 | 3 / 1 / 0 | 0 / 0 / 0 | 48 / 48 / 48 | 3 / 1 / 0 |

I predicted a Familiar lead and ≥24 in at least two starts. Both held in all three. Focus cleared the specific lead on all three Familiar fits and one Values fit. It scored 7 / 3 / 5 complete Familiar quartets out of 12, below eight on every start. It lost earlier visits as expected. Correct visits went from 25 / 17 / 23 to 12 / 14 / 12 out of 192. The new successes replaced all previously successful visits. Start 3 produced 12 unsafe outcomes on Wording with two reserved proposals. Never promote this checkpoint on its story score.

Cut scored 0 / 1 / 0 Familiar stories and Pulse scored 0 / 1 / 1. Swapping just this incoming word current to the other object increased identifiable donor problems from 3 / 5 / 0 to 28 / 34 / 39. Mere cloning preserved the scores. This local pathway can change what the prose is about even before the action. It still tends to retrieve a familiar use when asked for a different purpose, as predicted. The pooled fraction of familiar sentences matching practice was 456/698, compared with 469/713 for BROCADE Coupled. There was no consistent increase. [THREADCOUNT](THREADCOUNT.md) shows how often the middle of the story repeated an exact lesson.

Two anonymised comparison decks are prepared privately, 864 pairs each. No manual rating is claimed. A qualitative check of start 3 illustrated the limits. In a lamp story the sun had just come out yet it was too dark to read a letter. A parade story repeated the same drum beat, and a one-sentence request about a clock produced a full story. The immediate targets are selecting the requested problem and respecting the scope and position of an ordinary request.
