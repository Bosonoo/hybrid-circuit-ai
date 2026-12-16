"""Fingerprints of the texts of picture worlds 4, 6, 7, 8, 9 (and 10 where it is there): four readers and their reply
tables, two session lengths."""
import hashlib
import importlib
import os
import sys

sys.path.insert(0, sys.argv[1])
for name in ("desk_world4", "desk_world6", "desk_world7", "desk_world8", "desk_world9", "desk_world10"):
    if not os.path.exists(os.path.join(sys.argv[1], name + ".py")):
        continue
    m = importlib.import_module(name)
    h = hashlib.sha256()
    for seed in (11, 12, m.PRACTICE_FROM + 5, m.PRACTICE_FROM + 6):
        for turns in (m.PRACTICE_TURNS, m.LONG_TURNS):
            ids, rows = m.reader(seed, 300_000, turns, spans=True)
            h.update(ids.tobytes()), h.update(rows.tobytes())
    print(name, h.hexdigest()[:16])
