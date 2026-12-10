"""Which keys can each circuit typist hit? Every row asks for one key, again and again, for 400 beats."""
import sys
from collections import Counter

sys.path.insert(0, sys.argv[1])
import torch  # noqa: E402

import talk  # noqa: E402

dev = "cpu"
torch.set_num_threads(2)
for seed in (1, 2, 3):
    _, typist = talk.load_typist("circuit", seed, dev)
    chars = torch.arange(talk.KEYS)

    def chooser(n_done):
        return chars.clone()

    r = talk.closed_loop(None, typist, torch.zeros(talk.KEYS, 0, dtype=torch.long), 400, dev,
                         torch.Generator().manual_seed(0), chooser=chooser)
    keys = r["keys"].numpy()
    bad = []
    for c in range(talk.KEYS):
        want = talk.key_of(c)
        got = [int(k) for k in keys[c] if k >= 0]
        right = sum(g == want for g in got)
        if not got or right < len(got):
            bad.append((c, want, len(got), right, Counter(got).most_common(3)))
    print(f"seed {seed}: keys not always hit: " + ("none" if not bad else "; ".join(
        f"char id {c} (key {w}): {n} presses, {r} right, got {mc}" for c, w, n, r, mc in bad)), flush=True)
