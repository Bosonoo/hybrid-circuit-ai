"""Continue from the state training ended in (saved streams and carry): is the score there 2.4 bits, as in training?
Then from rest for 20 windows (7 minutes): does it recover?"""
import sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import stream as sm
torch.set_num_threads(4)
net, vocab, saved = sm.load(1, "cpu")
src = sm.Source(vocab); V = net.V
def score(streams, carry, windows):
    out = []
    with torch.no_grad():
        for w in range(windows):
            xh, xo, y, z = (torch.from_numpy(a) for a in sm.window(streams, 1024, V))
            lg, hl, carry = net.seq(xh, xo, carry)
            ce = F.cross_entropy(lg.reshape(-1, V + 1), y.reshape(-1), reduction="none").view_as(y)
            ch = y < V
            out.append((round(float(ce[ch].mean()) / sm.LN2, 3), round(float(ce[~ch].mean()) / sm.LN2, 4),
                        round(float(carry["h"].norm(dim=1).mean()), 2)))
    return out
rows = 16
st = [sm.Stream(src, np.random.default_rng([1, i, 77])) for i in range(rows)]
for s_, d in zip(st, saved["streams"][:rows]):
    s_.restore(d)
carry = {k: v[:rows] for k, v in saved["carry"].items()}
print("from the saved training state (answer bits, quiet bits, |h|):", score(st, carry, 2), flush=True)
st = [sm.Stream(src, np.random.default_rng([555, i])) for i in range(8)]
print("from rest, 20 windows:", score(st, net.blank(8), 20), flush=True)
