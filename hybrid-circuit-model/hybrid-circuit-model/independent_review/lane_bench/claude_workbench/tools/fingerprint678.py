"""Fingerprints of the texts of picture worlds 4, 6, 7 and 8: four readers and their reply tables, two session lengths."""
import hashlib
import importlib
import sys

sys.path.insert(0, sys.argv[1])
for name in ("desk_world4", "desk_world6", "desk_world7", "desk_world8"):
    m = importlib.import_module(name)
    h = hashlib.sha256()
    for seed in (11, 12, m.PRACTICE_FROM + 5, m.PRACTICE_FROM + 6):
        for turns in (m.PRACTICE_TURNS, m.LONG_TURNS):
            ids, rows = m.reader(seed, 300_000, turns, spans=True)
            h.update(ids.tobytes()), h.update(rows.tobytes())
    print(name, h.hexdigest()[:16])
