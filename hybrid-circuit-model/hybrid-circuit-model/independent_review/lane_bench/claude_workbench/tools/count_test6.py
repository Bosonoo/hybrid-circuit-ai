"""Counts of the fixed test text's turns of the new kinds in picture world 6 (no network): for pass_marks_v1_pilot6.txt."""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import circuit_v1_long as L  # noqa: E402

v1, cl = L.v1, L.cl
L.use_world(6)
v1.point()
try:
    out = {}
    for name, turns in (("fresh", L.dw.PRACTICE_TURNS), ("long", L.dw.LONG_TURNS)):
        ids, spans = cl.test_text(turns)
        rows = cl.replies(np.ones((ids.shape[0], ids.shape[1] - 1), dtype=bool), spans)
        d = v1.drawings(rows)
        out[name] = {k: v for k, v in d.items() if k.startswith("n_")}
        out[name]["replies"] = int(len(rows))
        out[name]["old_kinds"] = int((rows[:, 3] < 5).sum())
        kind = {k: rows[:, 3] == L.dw6.TURNS.index(k) for k in L.dw6.NEW}
        known, two = rows[:, 4] == 1, (rows[:, 9] & L.dw6.TWO) > 0
        four = kind["drew"] | kind["sum"] | kind["who"] | kind["more"]
        out[name]["n_empty"] = int((four & ~known).sum())
        out[name]["n_more_two_known"] = int((kind["more"] & two & known).sum())
        o = out[name]
        assert (o["n_see"] + o["n_choose"] + o["n_drew"] + o["n_sum"] + o["n_who"] + o["n_more"] + o["n_more_two_known"]
                + o["n_empty"] == o["n_new_kinds"]), o
    out["base"] = L.BASE6
finally:
    v1.unpoint()
print(json.dumps(out))
