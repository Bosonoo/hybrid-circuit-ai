# FOURCORNERS | Draws and commitments

[Study plan](https://github.com/Bosonoo/hybrid-circuit-ai/commit/7a306c06a1b93eb8169c01dec5f8d575005879b4) before draws. No skipped table. The hashes below freeze the data and masks before fitting. The commitments and four [construction tests](test_fourcorners.py) use only the standard library. The independent rectangle reconstruction uses column intersections, and the tests compare three pairs of sorted coordinates after deleting each variable in turn.

For each accepted table the line headed Draw gives its zero-based index, its identifier, the shuffle seed and the label seed. Each following line gives r, s, c, d, a and b, then the practice indices of (r,c), (r,d), (s,c) and (s,d). The order of the answers in Left is a b b a and in Right b a a b. The first table's first rectangle thus teaches two different answers for input (1,1), 14 in Left and 8 in Right. The original cyclic label differs from both.

```text
Skipped ()
Starts (2041420963, 407172583, 3997260130)
Mask digest bfe0f749acbca5ac2b0306c9f8afa213bbbe5d355d9074e0072ecf109c175ec9
Draw 0 3053555259 3775051269 2577911921
1 7 1 12 14 8 practice 57 150 34 31
10 18 2 6 4 20 practice 128 50 242 209
2 5 19 21 11 16 practice 283 292 106 24
16 21 3 9 2 13 practice 136 254 151 263
8 15 8 18 19 6 practice 173 270 234 96
13 17 10 20 10 22 practice 129 49 149 227
Assignment d1fde0669c8ac54e95b570c2561f496fa2e7de9ed1147adcfa71875f2c4aaebc
Decks f9dc8a5a700d28e9701acc480aa50350a021a2025d95909eb968d4db368ff398
Draw 1 3341860640 47166536 775689761
3 7 14 15 21 14 practice 259 1 282 142
12 13 18 22 0 2 practice 77 76 191 118
19 20 16 19 6 7 practice 2 185 198 121
0 9 8 17 5 17 practice 62 123 30 293
8 11 3 12 3 18 practice 178 10 155 279
2 18 4 10 4 9 practice 83 171 12 206
Assignment 1a14e604b34c9ad948272e9082faa65dd341760a93a341e829d74286e8075988
Decks 9e047f09981b14635aaa611dd217d025277e35468731e532193c0d6df34f3257
Draw 2 3703687255 3501721540 2261785120
9 22 7 14 3 9 practice 235 157 121 175
0 11 4 13 20 2 practice 80 50 166 70
1 15 17 19 16 22 practice 260 23 17 253
6 7 2 18 10 19 practice 179 27 233 11
17 19 8 22 17 11 practice 147 105 243 231
2 12 10 16 4 5 practice 214 48 53 81
Assignment ff96a563caa8bb1a18e06e1bdf41077d3c21d28741f50e7c1af9469c83b47c61
Decks 6a2f679af6f033bbe80b851c06889a57e7f31106c4a04ea0011786ce7f3bfcd0
Design digest 2d8f78848c429084934d1c8ef2e5913c7b2dc3ce780675fd6285d246a20ead91
```

See [the generator](fourcorners_cases.py). Assignment covers practice indices, label vectors sorted by practice index and groups in drawing order. Decks covers the four complete sets of practice, monitoring and reserved triples. The design digest includes draw-order rectangles, assignments and deck hashes. Mask digest covers the eleven orientations before adding complements. All hashes use SHA-256 and [the same encoding](factortable_cases.py) as the earlier experiment.

Run from the directory containing the [trainer](fourcorners_train.py). Use CPython 3.13.14 and CPU PyTorch 2.14.1 with OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS set to 1. Use a new trusted directory outside Git instead of WORK. Repeating the final command checks and continues a saved run. Every fit must reach the same endpoint.

```text
python -I -B -S fourcorners_cases.py
python -I -B -S test_fourcorners.py -v
python -I -B -u fourcorners_train.py WORK
```

Post-fit evaluation will use all 44 combinations of mask and decay. Only training inputs, model configuration and checks have been committed at this stage.
