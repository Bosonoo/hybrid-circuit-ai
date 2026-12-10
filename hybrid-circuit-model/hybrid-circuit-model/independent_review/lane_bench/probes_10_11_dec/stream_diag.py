"""Why is the stream network's held-out score worse than its training score? Bits per window from rest, held-out
records and training records, and after a long warm-up."""
import sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import stream as sm
torch.set_num_threads(4)
dev = "cpu"
net, vocab, saved = sm.load(1, dev)
src = sm.Source(vocab)
V = net.V
def run(held, rows=16, windows=6, W=1024, seed=4242):
    streams = [sm.Stream(src, np.random.default_rng([seed, i]), held=held) for i in range(rows)]
    carry = net.blank(rows); out = []
    with torch.no_grad():
        for w in range(windows):
            xh, xo, y, z = (torch.from_numpy(a) for a in sm.window(streams, W, V))
            lg, hl, carry = net.seq(xh, xo, carry)
            ce = F.cross_entropy(lg.reshape(-1, V + 1), y.reshape(-1), reduction="none").view_as(y)
            ch = y < V
            # answer chars by position in the window
            out.append(dict(window=w, answer=round(float(ce[ch].mean()) / sm.LN2, 3), quiet=round(float(ce[~ch].mean()) / sm.LN2, 4),
                            first_200_answer=round(float(ce[:, :200][ch[:, :200]].mean()) / sm.LN2, 3) if ch[:, :200].any() else None))
    return out
print("held-out records, from rest:", json.dumps(run(True)))
print("training records, from rest:", json.dumps(run(False, seed=777)))
print("state h norm at the end of training carry:", float(saved["carry"]["h"].norm(dim=1).mean()))
