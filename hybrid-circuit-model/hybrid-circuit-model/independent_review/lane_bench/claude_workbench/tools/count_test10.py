"""Counts of the fixed test text's turns in picture world 10 (no network): for pass_marks_v1_pilot9.txt."""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import circuit_v1_long as L  # noqa: E402

v1, cl = L.v1, L.cl
L.use_world(10)
v1.point()
try:
    ids, spans = cl.test_text(L.dw.PRACTICE_TURNS)
    rows = cl.replies(np.ones((ids.shape[0], ids.shape[1] - 1), dtype=bool), spans)
    d = v1.drawings(rows)
    o = {k: v for k, v in d.items() if k.startswith("n_")}
    o["replies"] = int(len(rows))
    o["old_kinds"] = int((rows[:, 3] < 5).sum())
    own, real, path = rows[:, 3] == L.dw6.TURNS.index("own"), (rows[:, 9] & L.dw6.REAL) > 0, (rows[:, 9] & L.dw6.SEE_PATH) > 0
    see = rows[:, 3] == L.dw6.TURNS.index("see")
    o["n_own_path"] = int((own & path).sum())
    o["n_see_real_path"] = int((see & real & path).sum())
    o["n_own_clean"] = int((own & ~real).sum())
finally:
    v1.unpoint()
L.use_world(1)
print(json.dumps(o))
