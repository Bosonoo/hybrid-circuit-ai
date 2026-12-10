"""Which rows make the held-out score huge? Per-row answer bits for the held-out check's own streams; the worst
answer shown with what was heard before it."""
import sys, json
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
with torch.no_grad():
    for w in range(2):
        xh, xo, y, z = (torch.from_numpy(a) for a in sm.window(streams, 1024, V))
        lg, hl, carry = net.seq(xh, xo, carry)
        ce = F.cross_entropy(lg.reshape(-1, V + 1), y.reshape(-1), reduction="none").view_as(y) / sm.LN2
        ch = y < V
        per = [(round(float(ce[r][ch[r]].mean()), 2), int(ch[r].sum())) for r in range(rows)]
        print("window", w, "per row (bits, answer chars):", per)
        r = int(np.argmax([p[0] for p in per]))
        t = int(torch.argmax(ce[r] * ch[r]))
        p = torch.softmax(lg[r, t], -1)
        print(f" worst row {r}, tick {t}: target {dec([int(y[r, t])])!r}, bits {float(ce[r, t]):.1f}, P(quiet) {float(p[V]):.4f}, top {dec([int(p.argmax())])!r} {float(p.max()):.3f}")
        lo = max(0, t - 250)
        print("  heard:", dec(xh[r, lo:t + 40].tolist()))
        print("  said: ", dec(y[r, lo:t + 40].tolist()))
        print("  bits along the answer:", [round(float(b), 1) for b, c in zip(ce[r, lo:t + 40], ch[r, lo:t + 40]) if c][:80])
