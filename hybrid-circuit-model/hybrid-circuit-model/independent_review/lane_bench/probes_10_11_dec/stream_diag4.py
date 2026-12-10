"""When does a row break? Each answer's mean bits, in order, for the first 3 windows of the held-out streams."""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, sys.argv[1])
import stream as sm
torch.set_num_threads(4)
net, vocab, saved = sm.load(1, "cpu")
src = sm.Source(vocab); V = net.V
rows = 16
streams = [sm.Stream(src, np.random.default_rng([4242, i]), held=True) for i in range(rows)]
carry = net.blank(rows)
dec = lambda a: "".join("_" if (c < 0 or c >= V) else vocab.decode([int(c)]) for c in a)
ans = [[] for _ in range(rows)]
first = {}
with torch.no_grad():
    for w in range(3):
        xh, xo, y, z = (torch.from_numpy(a) for a in sm.window(streams, 1024, V))
        if w == 0:
            for r in (1, 9, 15, 0):
                first[r] = (dec(xh[r, :200].tolist()), dec(y[r, :200].tolist()))
        lg, hl, carry = net.seq(xh, xo, carry)
        ce = F.cross_entropy(lg.reshape(-1, V + 1), y.reshape(-1), reduction="none").view_as(y) / sm.LN2
        ch = (y < V).numpy()
        for r in range(rows):
            seg = np.split(np.arange(1024), np.nonzero(np.diff(ch[r].astype(int)))[0] + 1)
            for s_ in seg:
                if ch[r, s_[0]]:
                    ans[r].append((w * 1024 + int(s_[0]), round(float(ce[r, s_].mean()), 1)))
for r in range(rows):
    print(r, ans[r][:8])
for r, (h, s) in first.items():
    print(r, "heard:", h); print(r, "said: ", s)
