# Which skills stayed as the same models learned more?

Every cell gives **counts for seeds 1 · 2 · 3**. C uses the charge circuit.
G uses matched GRUs. Read down one column within a family. Each row
is a complete model at that point. Combining different rows would give
an inflated impression of what a single model can do.

These are repeated measurements on the original panels. A high count
here can still miss a gate for transfer, controls, stillness or
retention. The links lead to the full reports and the [log](../LOG.md)
gives the registered tests. [Reproduce the counts](history.py) from
this directory with `python -I -B history.py`.

## Conversation and memory

Old counts subject mentions on 234 paired M2 prompts. Subject counts T1 replies naming
the topic. Exact requires the reference sentence. Eight counts whole
30-message visits with all eight facts right. New uses the first
F1 set of held phrasings. Both means getting both halves of an F1
familiar follow-up pair right. None of these tests checks the truth
of every sentence.

| Model | Old /234 | Subject /234 | Exact /234 | Eight /128 | New /128 | Both /224 |
|---|---:|---:|---:|---:|---:|---:|
| [C I1](results/I1/digest.txt) | 199 · 190 · 188 | 194 · 180 · 177 | 16 · 16 · 11 | 123 · 122 · 128 | 100 · 108 · 111 | 176 · 220 · 194 |
| [C I1R](results/I1R/digest.txt) | 205 · 186 · 190 | 193 · 178 · 182 | 16 · 16 · 13 | 128 · 123 · 128 | 111 · 112 · 109 | 224 · 223 · 224 |
| [C H1](results/H1/digest.txt) | 205 · 186 · 190 | 193 · 178 · 182 | 16 · 16 · 13 | 128 · 123 · 128 | 111 · 112 · 109 | 97 · 169 · 153 |
| [C H1R](results/H1R/digest.txt) | 204 · 185 · 191 | 50 · 59 · 87 | 2 · 4 · 2 | 128 · 123 · 128 | 115 · 112 · 104 | 224 · 224 · 224 |
| [C Q1](results/Q1/digest.txt) | 199 · 188 · 194 | 186 · 176 · 176 | 16 · 16 · 12 | 127 · 121 · 114 | 110 · 108 · 85 | 216 · 217 · 213 |
| [C Q1R](results/Q1R/digest.txt) | 203 · 186 · 184 | 188 · 171 · 177 | 17 · 16 · 11 | 125 · 118 · 126 | 120 · 110 · 109 | 223 · 224 · 224 |
| [C O1](results/O1/digest.txt) | 203 · 186 · 184 | 188 · 171 · 177 | 17 · 16 · 11 | 125 · 118 · 126 | 67 · 84 · 110 | 109 · 199 · 102 |
| [C O1R](results/O1R/digest.txt) | 203 · 186 · 184 | 188 · 171 · 177 | 17 · 16 · 11 | 125 · 118 · 126 | 120 · 110 · 109 | 223 · 224 · 223 |
| [C Y1](results/Y1/digest.txt) | 202 · 183 · 186 | 183 · 175 · 175 | 15 · 18 · 13 | 126 · 117 · 128 | 116 · 108 · 118 | 224 · 224 · 223 |
| [C Y1R](results/Y1R/digest.txt) | 197 · 186 · 186 | 187 · 169 · 179 | 15 · 18 · 10 | 108 · 107 · 117 | 108 · 95 · 110 | 224 · 224 · 223 |
| [C Z1](results/Z1/digest.txt) | 194 · 192 · 186 | 191 · 180 · 176 | 15 · 18 · 12 | 123 · 117 · 120 | 117 · 113 · 114 | 224 · 224 · 223 |
| [C Z1R](results/Z1R/digest.txt) | 197 · 191 · 190 | 188 · 171 · 180 | 17 · 16 · 10 | 126 · 118 · 124 | 120 · 104 · 113 | 224 · 224 · 223 |
| [C J2](results/J2/digest.txt) | 197 · 191 · 190 | 188 · 171 · 180 | 17 · 16 · 10 | 126 · 118 · 124 | 120 · 104 · 113 | 224 · 224 · 223 |
| [C J2R](results/J2R/digest.txt) | 197 · 191 · 190 | 188 · 171 · 180 | 17 · 16 · 10 | 126 · 118 · 124 | 120 · 104 · 113 | 224 · 224 · 223 |
| [G I1](results/I1/digest.txt) | 167 · 189 · 195 | 128 · 163 · 187 | 9 · 13 · 11 | 124 · 128 · 128 | 126 · 122 · 111 | 174 · 217 · 194 |
| [G I1R](results/I1R/digest.txt) | 164 · 186 · 195 | 129 · 159 · 191 | 9 · 11 · 11 | 126 · 125 · 128 | 127 · 121 · 117 | 218 · 221 · 220 |
| [G H1](results/H1/digest.txt) | 164 · 185 · 195 | 129 · 159 · 191 | 9 · 11 · 11 | 126 · 125 · 128 | 127 · 121 · 117 | 93 · 106 · 134 |
| [G H1R](results/H1R/digest.txt) | 167 · 183 · 195 | 25 · 58 · 51 | 0 · 2 · 0 | 126 · 125 · 128 | 127 · 121 · 117 | 224 · 224 · 223 |
| [G Q1](results/Q1/digest.txt) | 164 · 184 · 191 | 127 · 156 · 181 | 11 · 13 · 14 | 127 · 126 · 124 | 126 · 116 · 113 | 217 · 217 · 206 |
| [G Q1R](results/Q1R/digest.txt) | 166 · 186 · 188 | 134 · 162 · 185 | 13 · 16 · 13 | 125 · 128 · 127 | 124 · 119 · 112 | 224 · 224 · 224 |
| [G O1](results/O1/digest.txt) | 166 · 186 · 188 | 134 · 162 · 185 | 13 · 16 · 13 | 125 · 128 · 127 | 124 · 91 · 112 | 121 · 142 · 151 |
| [G O1R](results/O1R/digest.txt) | 166 · 186 · 188 | 134 · 162 · 185 | 13 · 16 · 13 | 125 · 128 · 127 | 124 · 119 · 112 | 224 · 224 · 224 |
| [G Y1](results/Y1/digest.txt) | 166 · 186 · 192 | 127 · 160 · 191 | 11 · 14 · 14 | 126 · 128 · 128 | 123 · 122 · 114 | 224 · 224 · 224 |
| [G Y1R](results/Y1R/digest.txt) | 165 · 188 · 193 | 112 · 155 · 187 | 13 · 15 · 10 | 112 · 112 · 118 | 116 · 100 · 114 | 223 · 224 · 224 |
| [G Z1](results/Z1/digest.txt) | 164 · 187 · 194 | 114 · 160 · 183 | 9 · 15 · 14 | 118 · 114 · 125 | 116 · 112 · 115 | 224 · 224 · 224 |
| [G Z1R](results/Z1R/digest.txt) | 167 · 190 · 195 | 117 · 158 · 184 | 12 · 15 · 12 | 118 · 119 · 124 | 117 · 110 · 114 | 224 · 224 · 224 |
| [G J2](results/J2/digest.txt) | 167 · 190 · 195 | 117 · 158 · 184 | 12 · 15 · 12 | 118 · 119 · 124 | 117 · 110 · 114 | 224 · 224 · 224 |
| [G J2R](results/J2R/digest.txt) | 167 · 190 · 195 | 117 · 158 · 184 | 12 · 15 · 12 | 118 · 119 · 124 | 117 · 110 · 114 | 224 · 224 · 224 |

## Speaking, drawing and acting

Point uses a named target. Picture requires a complete twelve-stroke
picture in new wording. Six requires all six outcomes in an I1 visit.
The second table requires a complete colour answer and a held reach
after following three or six links with names absent from training.

| Model | Point /384 | Picture /192 | Six /128 |
|---|---:|---:|---:|
| [C I1](results/I1/digest.txt) | 384 · 384 · 357 | 192 · 192 · 192 | 1 · 0 · 0 |
| [C I1R](results/I1R/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 113 · 128 · 128 |
| [C H1](results/H1/digest.txt) | 359 · 384 · 384 | 192 · 174 · 192 | 101 · 113 · 128 |
| [C H1R](results/H1R/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 113 · 128 · 128 |
| [C Q1](results/Q1/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 108 · 128 · 128 |
| [C Q1R](results/Q1R/digest.txt) | 384 · 384 · 384 | 163 · 186 · 190 | 108 · 128 · 124 |
| [C O1](results/O1/digest.txt) | 384 · 384 · 384 | 163 · 186 · 190 | 0 · 21 · 1 |
| [C O1R](results/O1R/digest.txt) | 384 · 384 · 384 | 163 · 186 · 190 | 108 · 128 · 124 |
| [C Y1](results/Y1/digest.txt) | 384 · 384 · 384 | 161 · 185 · 188 | 107 · 121 · 127 |
| [C Y1R](results/Y1R/digest.txt) | 384 · 384 · 384 | 153 · 163 · 191 | 104 · 112 · 125 |
| [C Z1](results/Z1/digest.txt) | 384 · 384 · 384 | 158 · 184 · 192 | 110 · 122 · 128 |
| [C Z1R](results/Z1R/digest.txt) | 384 · 384 · 384 | 163 · 181 · 192 | 95 · 117 · 126 |
| [C J2](results/J2/digest.txt) | 384 · 384 · 384 | 163 · 181 · 192 | 88 · 114 · 121 |
| [C J2R](results/J2R/digest.txt) | 384 · 384 · 384 | 163 · 181 · 192 | 114 · 119 · 127 |
| [G I1](results/I1/digest.txt) | 384 · 382 · 384 | 181 · 192 · 192 | 0 · 0 · 1 |
| [G I1R](results/I1R/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 0 · 128 · 123 |
| [G H1](results/H1/digest.txt) | 306 · 384 · 384 | 190 · 187 · 192 | 0 · 80 · 119 |
| [G H1R](results/H1R/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 0 · 128 · 123 |
| [G Q1](results/Q1/digest.txt) | 384 · 384 · 384 | 192 · 192 · 192 | 0 · 124 · 125 |
| [G Q1R](results/Q1R/digest.txt) | 384 · 384 · 384 | 181 · 192 · 179 | 0 · 127 · 117 |
| [G O1](results/O1/digest.txt) | 384 · 384 · 384 | 181 · 192 · 179 | 0 · 1 · 4 |
| [G O1R](results/O1R/digest.txt) | 384 · 384 · 384 | 181 · 192 · 179 | 0 · 127 · 117 |
| [G Y1](results/Y1/digest.txt) | 384 · 371 · 384 | 179 · 192 · 184 | 0 · 128 · 127 |
| [G Y1R](results/Y1R/digest.txt) | 380 · 384 · 384 | 191 · 171 · 188 | 0 · 128 · 111 |
| [G Z1](results/Z1/digest.txt) | 365 · 384 · 384 | 191 · 180 · 186 | 0 · 123 · 108 |
| [G Z1R](results/Z1R/digest.txt) | 374 · 384 · 384 | 189 · 179 · 188 | 0 · 128 · 113 |
| [G J2](results/J2/digest.txt) | 384 · 384 · 384 | 189 · 179 · 188 | 3 · 1 · 101 |
| [G J2R](results/J2R/digest.txt) | 384 · 384 · 384 | 189 · 179 · 188 | 0 · 128 · 121 |

| Model | Three links /384 | Six links /384 |
|---|---:|---:|
| [C H1](results/H1/digest.txt) | 119 · 130 · 128 | 98 · 128 · 128 |
| [C H1R](results/H1R/digest.txt) | 384 · 384 · 379 | 184 · 384 · 171 |
| [C Q1](results/Q1/digest.txt) | 384 · 384 · 382 | 135 · 384 · 218 |
| [C Q1R](results/Q1R/digest.txt) | 384 · 384 · 382 | 136 · 384 · 195 |
| [C O1](results/O1/digest.txt) | 312 · 362 · 312 | 122 · 370 · 163 |
| [C O1R](results/O1R/digest.txt) | 384 · 384 · 380 | 136 · 384 · 195 |
| [C Y1](results/Y1/digest.txt) | 384 · 384 · 380 | 153 · 384 · 205 |
| [C Y1R](results/Y1R/digest.txt) | 384 · 384 · 381 | 153 · 384 · 222 |
| [C Z1](results/Z1/digest.txt) | 384 · 326 · 378 | 125 · 278 · 208 |
| [C Z1R](results/Z1R/digest.txt) | 384 · 353 · 380 | 159 · 342 · 190 |
| [C J2](results/J2/digest.txt) | 384 · 352 · 324 | 160 · 342 · 160 |
| [C J2R](results/J2R/digest.txt) | 384 · 352 · 380 | 159 · 342 · 191 |
| [G H1](results/H1/digest.txt) | 12 · 128 · 256 | 6 · 128 · 250 |
| [G H1R](results/H1R/digest.txt) | 3 · 372 · 384 | 3 · 376 · 384 |
| [G Q1](results/Q1/digest.txt) | 7 · 384 · 384 | 2 · 384 · 384 |
| [G Q1R](results/Q1R/digest.txt) | 9 · 384 · 384 | 6 · 382 · 383 |
| [G O1](results/O1/digest.txt) | 6 · 314 · 332 | 4 · 300 · 346 |
| [G O1R](results/O1R/digest.txt) | 9 · 384 · 384 | 6 · 382 · 383 |
| [G Y1](results/Y1/digest.txt) | 16 · 384 · 384 | 13 · 382 · 383 |
| [G Y1R](results/Y1R/digest.txt) | 15 · 384 · 384 | 11 · 380 · 383 |
| [G Z1](results/Z1/digest.txt) | 10 · 384 · 384 | 18 · 382 · 382 |
| [G Z1R](results/Z1R/digest.txt) | 7 · 384 · 384 | 7 · 383 · 383 |
| [G J2](results/J2/digest.txt) | 6 · 312 · 384 | 7 · 301 · 384 |
| [G J2R](results/J2R/digest.txt) | 13 · 384 · 384 | 11 · 380 · 383 |

## A person, two pets and a choice of activity

Count all twelve replies exactly, then individual replies. Familiar
uses new names with rehearsed language. Held also changes the wording.
Q1 uses the original rounded picture signal. Q1R uses the continuous
signal with more practice. [QA](results/QA/digest.txt) isolates the
effect of the signal alone.

| Model | Familiar /512 | Replies /6,144 | Held /512 | Replies /6,144 |
|---|---:|---:|---:|---:|
| [C Q1](results/Q1/digest.txt) | 407 · 360 · 49 | 6025 · 5972 · 5493 | 0 · 0 · 0 | 3089 · 3080 · 2922 |
| [C Q1R](results/Q1R/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 159 · 135 · 178 | 5667 · 5576 · 5649 |
| [C O1](results/O1/digest.txt) | 247 · 338 · 254 | 5794 · 5958 · 5824 | 62 · 36 · 35 | 5270 · 5230 · 5024 |
| [C O1R](results/O1R/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 159 · 125 · 178 | 5667 · 5534 · 5649 |
| [C Y1](results/Y1/digest.txt) | 508 · 512 · 512 | 6140 · 6144 · 6144 | 24 · 11 · 60 | 4894 · 4405 · 4941 |
| [C Y1R](results/Y1R/digest.txt) | 508 · 512 · 512 | 6140 · 6144 · 6144 | 29 · 71 · 57 | 4598 · 4773 · 4743 |
| [C Z1](results/Z1/digest.txt) | 508 · 512 · 512 | 6140 · 6144 · 6144 | 7 · 41 · 49 | 4020 · 4578 · 4580 |
| [C Z1R](results/Z1R/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 8 · 33 · 30 | 4135 · 4188 · 4439 |
| [C J2](results/J2/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 8 · 33 · 30 | 4135 · 4188 · 4439 |
| [C J2R](results/J2R/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 8 · 33 · 30 | 4135 · 4188 · 4439 |
| [G Q1](results/Q1/digest.txt) | 330 · 476 · 452 | 5931 · 6108 · 6080 | 0 · 11 · 9 | 3531 · 3650 · 3808 |
| [G Q1R](results/Q1R/digest.txt) | 512 · 512 · 512 | 6144 · 6144 · 6144 | 200 · 123 · 163 | 5722 · 5514 · 5484 |
| [G O1](results/O1/digest.txt) | 352 · 355 · 204 | 5978 · 5968 · 5720 | 94 · 88 · 74 | 5373 · 5324 · 5169 |
| [G O1R](results/O1R/digest.txt) | 512 · 496 · 512 | 6144 · 6128 · 6144 | 200 · 123 · 163 | 5722 · 5514 · 5484 |
| [G Y1](results/Y1/digest.txt) | 512 · 508 · 512 | 6144 · 6140 · 6144 | 60 · 75 · 20 | 4792 · 4652 · 4453 |
| [G Y1R](results/Y1R/digest.txt) | 512 · 504 · 512 | 6144 · 6136 · 6144 | 26 · 13 · 26 | 4538 · 4294 · 4560 |
| [G Z1](results/Z1/digest.txt) | 512 · 508 · 512 | 6144 · 6140 · 6144 | 17 · 24 · 26 | 4429 · 4504 · 4162 |
| [G Z1R](results/Z1R/digest.txt) | 512 · 508 · 512 | 6144 · 6140 · 6144 | 51 · 4 · 19 | 4623 · 4305 · 4287 |
| [G J2](results/J2/digest.txt) | 512 · 508 · 512 | 6144 · 6140 · 6144 | 51 · 4 · 19 | 4623 · 4305 · 4287 |
| [G J2R](results/J2R/digest.txt) | 512 · 508 · 512 | 6144 · 6140 · 6144 | 51 · 4 · 19 | 4623 · 4305 · 4287 |

## Placing two marks from words

One asks for a single centred mark using new wording. Two names
two marks and their relative positions. Memory gives them one
at a time, makes a correction and asks for the drawing without
repeating either name. Held changes the wording. Delay adds 24
intervening turns. All counts require complete drawings.

| Model | One /640 | Two /320 | Memory /320 | Two held /320 | Memory held /320 | Delay /320 |
|---|---:|---:|---:|---:|---:|---:|
| [C O1](results/O1/digest.txt) | 166 · 289 · 8 | 320 · 320 · 320 | 320 · 320 · 320 | 320 · 268 · 280 | 226 · 227 · 304 | 320 · 320 · 320 |
| [C O1R](results/O1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 319 · 256 · 293 | 320 · 72 · 56 | 320 · 32 · 4 |
| [C Y1](results/Y1/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 320 · 256 · 292 | 320 · 72 · 56 | 320 · 32 · 4 |
| [C Y1R](results/Y1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 320 · 256 · 292 | 320 · 72 · 56 | 320 · 32 · 4 |
| [C Z1](results/Z1/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 320 · 256 · 292 | 320 · 72 · 56 | 320 · 32 · 4 |
| [C Z1R](results/Z1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 320 · 256 · 292 | 320 · 72 · 56 | 320 · 32 · 4 |
| [C J2](results/J2/digest.txt) | 592 · 640 · 640 | 295 · 320 · 320 | 261 · 32 · 6 | 320 · 256 · 292 | 308 · 72 · 56 | 270 · 32 · 4 |
| [C J2R](results/J2R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 320 · 32 · 6 | 320 · 256 · 292 | 320 · 72 · 56 | 320 · 32 · 4 |
| [G O1](results/O1/digest.txt) | 504 · 433 · 560 | 320 · 320 · 320 | 122 · 320 · 320 | 308 · 304 · 308 | 71 · 262 · 293 | 101 · 320 · 320 |
| [G O1R](results/O1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 56 · 104 | 320 · 320 · 320 | 0 · 54 · 118 | 0 · 44 · 113 |
| [G Y1](results/Y1/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 49 · 100 | 320 · 320 · 320 | 0 · 53 · 119 | 0 · 44 · 116 |
| [G Y1R](results/Y1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 52 · 98 | 320 · 320 · 320 | 0 · 53 · 119 | 0 · 44 · 110 |
| [G Z1](results/Z1/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 52 · 99 | 320 · 320 · 320 | 0 · 53 · 119 | 0 · 44 · 112 |
| [G Z1R](results/Z1R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 52 · 99 | 320 · 320 · 320 | 0 · 52 · 120 | 0 · 44 · 113 |
| [G J2](results/J2/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 52 · 102 | 320 · 320 · 320 | 0 · 56 · 117 | 0 · 44 · 110 |
| [G J2R](results/J2R/digest.txt) | 640 · 640 · 640 | 320 · 320 · 320 | 0 · 53 · 99 | 320 · 320 · 320 | 0 · 53 · 120 | 0 · 44 · 112 |

## Following a spoken route

Each count requires both a complete spoken answer and a held
reach after the given number of actions. The longest practice
history had eight actions. New also changes the wording.

| Model | 8 /384 | 8 new /384 | 64 /384 | 256 /384 |
|---|---:|---:|---:|---:|
| [C Y1](results/Y1/digest.txt) | 0 · 2 · 0 | 0 · 1 · 0 | 0 · 0 · 0 | 0 · 0 · 0 |
| [C Y1R](results/Y1R/digest.txt) | 366 · 371 · 384 | 150 · 212 · 67 | 37 · 38 · 383 | 10 · 22 · 383 |
| [C Z1](results/Z1/digest.txt) | 362 · 369 · 384 | 127 · 170 · 24 | 29 · 39 · 383 | 11 · 19 · 380 |
| [C Z1R](results/Z1R/digest.txt) | 361 · 369 · 384 | 117 · 190 · 46 | 32 · 38 · 381 | 10 · 15 · 380 |
| [C J2](results/J2/digest.txt) | 354 · 224 · 313 | 121 · 79 · 35 | 28 · 20 · 325 | 7 · 9 · 323 |
| [C J2R](results/J2R/digest.txt) | 361 · 369 · 384 | 117 · 190 · 46 | 32 · 38 · 381 | 9 · 15 · 380 |
| [G Y1](results/Y1/digest.txt) | 15 · 307 · 384 | 16 · 186 · 218 | 27 · 30 · 365 | 15 · 21 · 294 |
| [G Y1R](results/Y1R/digest.txt) | 7 · 377 · 384 | 16 · 329 · 239 | 6 · 223 · 381 | 6 · 105 · 374 |
| [G Z1](results/Z1/digest.txt) | 7 · 377 · 384 | 26 · 300 · 191 | 4 · 195 · 379 | 11 · 108 · 351 |
| [G Z1R](results/Z1R/digest.txt) | 6 · 377 · 384 | 13 · 285 · 151 | 7 · 201 · 369 | 8 · 114 · 345 |
| [G J2](results/J2/digest.txt) | 23 · 169 · 303 | 5 · 96 · 129 | 12 · 92 · 289 | 8 · 42 · 248 |
| [G J2R](results/J2R/digest.txt) | 5 · 377 · 384 | 18 · 285 · 151 | 8 · 201 · 369 | 11 · 114 · 347 |

## Using a corrected name as the start of a clue

Both the answer and the movement have to be right. All counts
are individual trials. See each report for the stricter groups,
controls and intended comparisons.

| Model | Two /384 | Six /384 | New /384 | Reordered /384 | Crossed /384 | Two pets /384 |
|---|---:|---:|---:|---:|---:|---:|
| [C Z1](results/Z1/digest.txt) | 0 · 0 · 384 | 0 · 0 · 243 | 0 · 1 · 46 | 0 · 0 · 378 | 0 · 0 · 234 | 0 · 0 · 384 |
| [C Z1R](results/Z1R/digest.txt) | 362 · 342 · 337 | 218 · 348 · 186 | 91 · 12 · 50 | 368 · 356 · 340 | 207 · 338 · 187 | 357 · 360 · 343 |
| [C J2](results/J2/digest.txt) | 362 · 332 · 265 | 214 · 338 · 163 | 89 · 18 · 38 | 368 · 345 · 278 | 198 · 329 · 160 | 357 · 343 · 282 |
| [C J2R](results/J2R/digest.txt) | 362 · 342 · 337 | 219 · 348 · 186 | 91 · 12 · 50 | 368 · 356 · 340 | 207 · 338 · 187 | 357 · 360 · 343 |
| [G Z1](results/Z1/digest.txt) | 4 · 318 · 332 | 11 · 324 · 322 | 3 · 108 · 67 | 11 · 348 · 331 | 19 · 308 · 336 | 1 · 314 · 349 |
| [G Z1R](results/Z1R/digest.txt) | 3 · 360 · 384 | 3 · 360 · 379 | 1 · 127 · 80 | 8 · 358 · 381 | 13 · 343 · 380 | 3 · 365 · 383 |
| [G J2](results/J2/digest.txt) | 15 · 177 · 383 | 18 · 161 · 376 | 0 · 94 · 82 | 18 · 151 · 381 | 17 · 175 · 380 | 18 · 169 · 382 |
| [G J2R](results/J2R/digest.txt) | 16 · 360 · 384 | 17 · 360 · 379 | 2 · 127 · 81 | 20 · 358 · 382 | 20 · 343 · 380 | 11 · 365 · 383 |

## Clicking when asked

Each pair needs both a click and a point without pressing at
the same target under different instructions. Only simulated
displays and local button tests are involved.

| Model | Familiar /192 | New /192 | Delay /192 | Displaced /192 | Buttons /192 |
|---|---:|---:|---:|---:|---:|
| [C J2](results/J2/digest.txt) | 179 · 180 · 191 | 89 · 89 · 126 | 190 · 181 · 186 | 171 · 179 · 190 | 176 · 177 · 192 |
| [C J2R](results/J2R/digest.txt) | 175 · 180 · 191 | 158 · 181 · 169 | 185 · 181 · 186 | 170 · 176 · 190 | 172 · 176 · 192 |
| [G J2](results/J2/digest.txt) | 191 · 192 · 192 | 126 · 101 · 96 | 5 · 36 · 65 | 171 · 190 · 192 | 190 · 189 · 191 |
| [G J2R](results/J2R/digest.txt) | 190 · 189 · 164 | 176 · 191 · 142 | 8 · 32 · 86 | 170 · 187 · 167 | 190 · 187 · 165 |
