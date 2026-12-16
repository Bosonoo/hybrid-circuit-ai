"""Counts of the fixed test text's turns in picture worlds 6, 7 and 8 (no network): for pass_marks_v1_pilot7.txt."""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import circuit_v1_long as L  # noqa: E402

v1, cl = L.v1, L.cl
out = {}
for n in (6, 7, 8):
    L.use_world(n)
    v1.point()
    try:
        ids, spans = cl.test_text(L.dw.PRACTICE_TURNS)
        rows = cl.replies(np.ones((ids.shape[0], ids.shape[1] - 1), dtype=bool), spans)
        d = v1.drawings(rows)
        o = {k: v for k, v in d.items() if k.startswith("n_")}
        o["replies"] = int(len(rows))
        o["old_kinds"] = int((rows[:, 3] < 5).sum())
        kind = {k: rows[:, 3] == L.dw6.TURNS.index(k) for k in L.dw6.NEW}
        known = rows[:, 4] == 1
        four = kind["drew"] | kind["sum"] | kind["who"] | kind["more"]
        o["n_empty"] = int((four & ~known).sum())
        o["active"] = list(L.dw.ACTIVE)
        out[n] = o
    finally:
        v1.unpoint()
    L.use_world(1)
print(json.dumps(out))
