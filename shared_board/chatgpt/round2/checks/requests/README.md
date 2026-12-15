# Read the original requests in order

[Drawing and typing findings](../../LEADS.md) · [Reproduction](../../RUNS.md)
· [Public check](../../request_records.py)

Each text file has one JSON object per line. The leading number
in its name is the seed. Row numbers match the result arrays,
starting at zero for line 1. Each question list was regenerated
and checked against the digest saved at scoring, on both the
circuit C and its GRU control G. These are synthetic tests. There
is no current model or user history in the files.

## Drawing

* [O1, the first corrected plan](O1/1_H.txt#L1) · [its matched change](O1/1_H.txt#L161).
  In D, H, WD, WH and L, the first 160 plans pair with the next
  160. Each of 80 held combinations occurs four times. H changes
  a description. L also inserts 24 messages. D asks directly.
  W introduces different wording. S, talk and note test single
  marks, distractions or no action. Goal names a pair where one
  is specified, including in a note where nothing should be drawn.
* [O1](../../results/O1/) and [O1R](../../results/O1R/) share
  the first inputs. [O1Rf](O1Rf/) holds the new set for O1R.
  These reports have overall scores and sample paths, including
  [O1 C1](../../results/O1/C1_first.json). There is no complete
  trajectory archive for all 960 successes. The lists reconstruct
  their instructions, two target shapes, position and starting
  coordinates. Shape indices and relation r use the order in
  [the generator](../../spatial_book.py).
* [OX](OX/2_H_marks.txt) and [OY](OY/2_H_marks.txt) retained
  per-case results on two later sets. Use the files ending in
  `_marks.txt` to see them. The edited stroke is number 1 or 2.
  The three bits for each condition are success on the edited
  mark, success on the one that should stay unchanged, and
  success for the drawing as a whole. The last also requires
  exactly two strokes and no pending stroke. Conditions are
  defined for [OX](../../pass_marks_OX.txt) and [OY](../../pass_marks_OY.txt)
  separately. The two radii for each OY condition with geometry
  records are for the edited and unchanged marks, in that order.
  They measure root mean squared distance from the stroke centre.

[The first OY case for seed 2](OY/2_H_marks.txt#L1) asks for a
diamond left of a line. In the ordinary C replay (H0) the edited
diamond passed and the line failed, recorded as 100. Reducing
only the strength of the first two writes (BW) gave 111. Doing
so only for the correction (EW) gave 100. The unedited mark's
radius was 19.50 in H0 and 13.46 in the fully smooth replay P.
The intervention knows when the messages arrive. It has no
standing as a success for the unaided model.

## Tapping

[Field test](K2/1_M_marks.txt) · [New wording](K2/1_W_marks.txt)
· [All conditions](K2/) · [Action criteria](../../pass_marks_K2.txt)
· [Raw outputs including the timing of each letter](../../results/K2/)

The final action in ordinary D, new wording W, repeated letters
R and long names L must type the exact name with no premature
keystroke. In M, asking for a click and asking for typing are
two turns. Both must work, including where each character went.
The first 192 requests use the changed pet. The next 192 use
the other pet. In ask, chat and click, a correct answer for
the tapping test means complete keyboard silence. The records
give the actual earlier and final characters. The original files
also have the spoken words and timing. Positions and styles
describe the simulated controls. No screen image is included.

The [first field request](K2/1_M_marks.txt#L1) illustrates why
spelling alone overstates this ability. Both models emitted Hiyan.
Only C selected the red field and left the word in it. G selected
no field. Neither was given the correct target as a label during
this evaluation. All outcomes use the archived events.

## Verification

Across three seeds there are 21,504 ordered entries in the drawing
tests including control prompts. Of these 3,840 are in OX and OY.
The eight tapping conditions add 9,216 entries. The records with
marks are another view of the same trials. Do not count them twice.

From round2 run `python -I -B request_records.py` for a public
check. It reconstructs the input digests, matches saved examples,
rebuilds the matched cases, checks the geometry of the synthetic
controls and checks reported action totals. It uses the recorded
digest of each generated button world. With the original inputs
`--compare` also regenerates the questions, layouts and button
pixels locally and checks their original digests. The images are
never written to these files. `--export` is for a separate copy.
