"""The parts of pass_marks_v1_run3.txt that do not depend on pilot 5 (figures are checked against the digests by the
cell that fills the rest)."""
WHY_HEAD = [
    "v1 is run 2's network (pass_marks_v1_run2.txt, NOTES 3 and 4): arm CF, about 5 million numbers. Six of the eight "
    "lines it was read against hold on every seed, and the two drawing lines miss on the eight pictures held back from "
    "practice (named 53.05, 15.49 and 0.94 times in 100; from memory 0.00, 14.88 and 0.00). The owner named it v1 on "
    "16 December and asked for v1.1 to be better.",
    "Four pilots at a million numbers and 6,000 updates chose what this run is. Each had its pass marks first and has "
    "its closing notes (pass_marks_v1_pilot2.txt to pass_marks_v1_pilot5.txt). Seeds 1, 2, 3 throughout.",
    "  Pilot 2, a wider picture world (four sizes, 128 pictures, 16 held back; the picture changed and asked about one "
    "word at a time): named in the request, a never-practised picture is drawn 59.23, 46.35 and 32.62 times in 100 where "
    "the old world gave 14.55, 0.00 and 11.74. From memory: 3.23, 2.42 and 2.42.",
    "  Pilot 3, the arm: CFB (CF with a loop and a reset line in its bank) against CF, six pairs of runs. \"I don't "
    "know.\" 95.15 against 74.27 on the mean, questions 11 turns or more later 57.52 against 47.51, \"Draw my picture.\" "
    "64.70 against 43.65. Every mark held; the arm is CFB.",
    "  Pilot 4, the picture said before it is drawn from memory (desk_world3.py). With CFB: practised pictures from "
    "memory 98.34, 99.11 and 91.96 (54.62, 71.00 and 67.88 without), held-back ones 67.21, 72.95 and 61.48 (2.42, 9.68 "
    "and 8.06 without), held-back pictures named 73.68, 81.58 and 62.72 (38.20, 59.66 and 24.89 without), the five "
    "talk threads' mean 77.71 against 76.62. With CF the same picture. Every mark held for both.",
]
SEEN_HEAD = (
    "The digests of pilots 2 to 5 and the looks at their networks, v1's digest, and CL7's. Pilot 4's CFB set, at a "
    "million numbers and 6,000 updates on desk_world3.py's text, already holds seven of the eight lines below on every "
    "seed: B1 81.00, 81.12, 76.74; B2 63.87, 65.16, 54.19; B3 93.22, 90.95, 94.87; B4 69.43, 69.24, 63.05; B5 96.30, "
    "97.48, 94.95; B8 10 of 10; and misses B6 on one seed (95.64, 96.33, 86.24).")
SEEN_TAIL = (
    "Of this run: nothing. No run of set run3 or run3_time has started, and no CFB network of this size has been "
    "trained by anyone: CL7's and the pilots' are of a million numbers, and run 2's five million were CF's. The loop's "
    "and the reset line's rate (0.002) was chosen at a million numbers.")
FOLLOWS_EXTRA = [
    "6. If a run's practice breaks down (its bits a character are not a number, or after update 2,000 they stand "
    "above 0.25, where run 2's three runs stood at 0.17) all three are stopped and it is reported as that. One "
    "revision is then allowed and no other: the same run with the loop's and the reset line's numbers stepping with the "
    "rest of the bank's own (without --new), which is the one setting here that has not been tried at this size.",
]
