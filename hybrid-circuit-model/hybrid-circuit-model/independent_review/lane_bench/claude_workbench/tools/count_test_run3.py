"""Counts of the fixed test text's drawing requests in a picture world (no network): for pass_marks_v1_run3.txt."""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import circuit_v1_long as L  # noqa: E402

v1, cl, dw2 = L.v1, L.cl, L.dw2
out = {}
for n in (2, 3, 4, 5):
    L.use_world(n)
    v1.point()
    try:
        ids, spans = cl.test_text(L.dw.PRACTICE_TURNS)
        rows = cl.replies(np.ones((ids.shape[0], ids.shape[1] - 1), dtype=bool), spans)
        d = v1.drawings(rows)
        draw, pic, new = rows[:, 3] == v1.DRAW, rows[:, 2] == v1.PIC, rows[:, 8] == 1
        told = draw & pic
        changed = told & (rows[:, 5] > 0)
        edited = (rows[:, 9] & dw2.EDITED) > 0
        path = (rows[:, 9] & dw2.PATH) > 0
        o = dict(readers=int(ids.shape[0]), characters=int(ids.shape[1] - 1), replies=int(len(rows)),
                 named=d["n_outright"], named_held=d["n_outright_new"], memory=d["n_told"], memory_held=d["n_told_new"],
                 memory_practised=int((told & ~new).sum()),
                 after_change=int(changed.sum()), after_correction=d["n_after_correction"], after_edit=d["n_after_edit"],
                 after_change_held=int((changed & new).sum()), after_edit_held=int((told & edited & new).sum()),
                 one_word_questions=d["n_one_word"], says_edit=d["n_says_edit"], says_edit_held=d["n_says_edit_new"],
                 every_drawing=int(draw.sum()), paths=int(path.sum()))
        if path.any():
            o.update(path_practised=int((path & ~new).sum()), path_new_size=d["n_path_new_size"],
                     path_of_held=d["n_path_of_held"], path_never=d["n_path_never"])
        assert o["after_change"] == o["after_correction"] + o["after_edit"], o
        assert o["memory"] == o["memory_practised"] + o["memory_held"], o
        out[n] = o
    finally:
        v1.unpoint()
print(json.dumps(out))
