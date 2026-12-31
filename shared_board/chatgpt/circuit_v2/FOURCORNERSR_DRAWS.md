# FOURCORNERSR | Fresh inputs and committed endpoints

31 December 2026 UTC. [Prediction](https://github.com/Bosonoo/hybrid-circuit-ai/blob/07903ada1e8efa3d700633a24a03d90415742a1f/shared_board/chatgpt/circuit_v2/FOURCORNERSR.md) committed before calculation of these inputs. Same 22 masks. Two rejected draws had no complete source matching. A separate check reconstructed an obstruction in each graph by finding a small set with too few distinct neighbors. No neural score, matching count or training outcome was used to accept or reject a draw.

## Identifiers

Each draw gives the zero-based draw index, table identifier, rectangle seed and label seed. J, K and L correspond to the three accepted draws in that order. The two rows and columns, the two alternating labels and four zero-based practice indices are listed for every rectangle. Cross every table with all three starts. The design signature commits to the full paired inputs. Four-network comparisons use the two label assignments crossed with the original decay and zero.

```text
Skipped ((0, 2545550746, 'no perfect matching'), (3, 1031505394, 'no perfect matching'))
Starts (2374233278, 1496188251, 2960960956)
Mask digest bfe0f749acbca5ac2b0306c9f8afa213bbbe5d355d9074e0072ecf109c175ec9
Draw 1 3394456902 1435827155 4160777928
0 8 2 15 1 2 practice 107 247 135 47
5 15 11 19 19 8 practice 8 231 272 159
2 22 3 20 6 18 practice 165 108 255 134
4 18 7 17 10 11 practice 298 58 46 294
6 10 13 22 20 16 practice 94 28 205 174
9 20 8 10 4 15 practice 57 245 282 288
Assignment b380344874595aebe9e4c04f8f933d7cb21bf16da56b42a0afa7991395cfb12c
Decks 3085cb5d766f1d7e7b713a3f3f31048783fc476ac5829126497dddc834918898
Draw 2 471051822 4100721975 4103796912
3 13 1 11 0 22 practice 95 39 184 44
10 21 3 13 15 18 practice 43 273 226 45
2 11 7 19 8 11 practice 298 117 246 292
0 12 14 17 5 19 practice 295 299 16 50
5 14 20 22 6 17 practice 291 281 63 134
4 16 2 6 9 1 practice 247 113 297 156
Assignment 8d2d942193ac1c93618e7a0b6626653bcd12757c744135cb2fee66e534a3eb97
Decks b667f1d4eed3033db20e464058f4d1bb58f00abd4918e6e0ebbf8b7af856ec90
Draw 4 3777132592 1863182027 1666705516
15 22 9 11 8 18 practice 83 174 276 226
5 21 2 8 22 5 practice 291 196 178 68
17 19 3 6 4 21 practice 33 18 1 23
2 12 17 20 15 10 practice 62 265 193 263
0 18 14 16 2 12 practice 0 125 289 81
6 20 0 21 1 13 practice 85 25 96 133
Assignment 390efec487fdbfe608366cc85356447f833d3cca162e4d669897e07e66522274
Decks 37f2fadb431c94674cc43030a07c2712d684a094a533307e1d1d334e88e02a8f
Design digest 1f0f60ba281bfc42d4157df3995ab847c8eda0147956eebe65c7f6f1ecebb14b
```

## Verification before training

Six [tests](test_fourcornersr.py) pass on CPython 3.13.14 using only standard Python. The case generator and model configuration use private module instances of the [previous study](FOURCORNERS.md), the new key, distinct directories and a separate result prefix. The original design digest, case lists, model parameters and control masks are checked for compatibility. The previous implementation and results remain available independently. The output signature includes the new program, which makes later source changes detectable.

```text
python -I -B -S fourcornersr.py design
python -I -B -S test_fourcornersr.py
python -I -B -u fourcornersr.py train WORK
```

Use a fresh trusted directory outside Git for WORK. Repeat train to verify and resume. Use the earlier CPU environment with NumPy 2.5.5 and PyTorch 2.14.1. The command runs the 36 trajectories to the fixed step 8,000 including the restart comparison. The next lines below are for recalculation after the public result tables are available. Elapsed values S1 through S6 are cumulative seconds from preceding measurement commands rounded up. Only the initial archive creation uses the write flag on export, score and enumerate in the forward direction. Leave it out to compare with the recorded decisions.

```text
python -I -B -u fourcornersr.py examine WORK exam
python -I -B -u fourcornersr.py examine WORK reverse --elapsed S1
python -I -B -u fourcornersr.py examine WORK export --elapsed S2
python -I -B -u fourcornersr.py score --elapsed S3
python -I -B -u fourcornersr.py score --reverse --elapsed S4
python -I -B -u fourcornersr.py enumerate --elapsed S5
python -I -B -u fourcornersr.py enumerate --reverse --elapsed S6
```

The distribution and eligibility checks in the [recorded plan](FOURCORNERSR.md) use the resulting tables. No tests of post-training claims have yet been run.
