"""Control for l2_dt.py's selftest (12 Dec 2026, Claude): the same parity check on layered.py's own L2, unchanged.
Is a logit gap of about 1e-8 in 64-bit what layered.py's parallel scan gives on these runs anyway?"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_dt as L  # noqa: E402

rm, tn, ly, talk = L.rm, L.tn, L.ly, L.talk
dev = "cuda" if torch.cuda.is_available() else "cpu"
rm.set_data("turns")
vocab = rm.vocab_of_text()
V = vocab.size
NL, _ = rm.vocab_ids(vocab)
text = L.split_text(L.load_text(rm.TEXT))[0]
runs12 = tn.Turns(text, vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=12, max_heard=1536)
x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs12.batch(1, 0, 3), None, NL, False))
base = L._Base("L2", V, 5, dev, width=100)
for S in (4, 2):
    dt = talk.CHAR_S / S
    with torch.no_grad():
        lg = base.seq_forward(x, S, dt, dtype=torch.float64)
        P = base.physical(torch.float64)
        st = base.start(x.shape[0], dtype=torch.float64)
        worst, worst300 = 0.0, 0.0
        for t in range(x.shape[1]):
            st = base.char(st, x[:, t], S, dt, P)
            gap = float((base.logits(st) - lg[:, t]).abs().max())
            worst = max(worst, gap)
            if t < 300:
                worst300 = max(worst300, gap)
    print(f"layered.py's own L2 (width 100, seed 5), S={S}, 64-bit, the same 3 twelve-turn runs with their silences "
          f"({x.shape[1]} steps): largest logit gap {worst:.1e} (first 300 steps: {worst300:.1e})", flush=True)

net = L.LayeredDtNet(V, 5, dev, width=100)
with torch.no_grad():
    net.dt_gain.fill_(1.0)
xc, dtl, yc, mc = L.compress(x, y, m)
for S in (4, 2):
    dt = talk.CHAR_S / S
    with torch.no_grad():
        lg = net.seq_forward_dt(xc, dtl, S, dt, dtype=torch.float64)
        P = net.physical(torch.float64)
        st = net.start(x.shape[0], dtype=torch.float64)
        pos = [0] * x.shape[0]
        worst, worst300 = 0.0, 0.0
        for t in range(x.shape[1]):
            st = net.char(st, x[:, t], S, dt, P)
            lt = net.logits(st)
            for r in torch.nonzero(x[:, t] >= 0)[:, 0].tolist():
                gap = float((lt[r] - lg[r, pos[r]]).abs().max())
                worst = max(worst, gap)
                if pos[r] < 300:
                    worst300 = max(worst300, gap)
                pos[r] += 1
    print(f"L2-dt (width 100, seed 5), S={S}, 64-bit, the same runs compressed: largest logit gap {worst:.1e} "
          f"(first 300 heard characters: {worst300:.1e})", flush=True)
print("exit=0", flush=True)
