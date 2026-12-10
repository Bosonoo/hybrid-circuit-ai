"""The lean seq_copy gives the old one's numbers and gradients (CPU), on a run of turns."""
import sys

HERE = sys.argv[1]
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import remember as r  # noqa: E402
import turns as tn  # noqa: E402

r.set_data("turns")
vocab = r.vocab_of_text()
NL, _ = r.vocab_ids(vocab)
runs = tn.Turns(r.split_text(r.load_text(r.TEXT))[0], vocab, r.CUT, r.SIL_MAX, r.SIL)
x, y, m = (torch.from_numpy(a) for a in r.make_batch(runs.batch(1, 3, 16), None, NL, False))
net = r.build("H", vocab, 1, "cpu")


def old_copy(self, x, o):
    B, T = x.shape
    heard = x >= 0
    keys = r.q8(torch.sigmoid(self.wk(o)))
    q = torch.sigmoid(self.wq(o))
    t_idx = torch.arange(T)
    nxt_at = torch.full((B, T), T, dtype=torch.long)
    nxt_ch = torch.full((B, T), -1, dtype=torch.long)
    run_at = torch.full((B,), T, dtype=torch.long)
    run_ch = torch.full((B,), -1, dtype=torch.long)
    for i in range(T - 1, -1, -1):
        nxt_at[:, i], nxt_ch[:, i] = run_at, run_ch
        run_at = torch.where(heard[:, i], torch.full_like(run_at, i), run_at)
        run_ch = torch.where(heard[:, i], x[:, i], run_ch)
    use = heard[:, None, :] & (nxt_at[:, None, :] <= t_idx[None, :, None])
    sc = self.log_sharp_copy.exp() * torch.einsum("btd,bid->bti", q - 0.5, keys - 0.5)
    sc = sc.masked_fill(~use, float("-inf"))
    sc = torch.cat([torch.zeros_like(sc[:, :, :1]), sc], 2)
    w = torch.softmax(sc, -1)[:, :, 1:]
    cp = torch.zeros(B, T, self.V).scatter_add(2, nxt_ch.clamp(min=0)[:, None, :].expand(B, T, T), w)
    return self.log_copy_k.exp() * cp


res = []
for f in (None, old_copy):
    if f is not None:
        net.seq_copy = lambda xx, oo: old_copy(net, xx, oo)
    net.zero_grad()
    bits, lg = net.seq_loss(x, y, m, want_logits=True)
    bits.backward()
    res.append((float(bits), lg, {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}))
gd = max(float((res[0][2][n] - res[1][2][n]).abs().max()) for n in res[0][2])
print("T =", x.shape[1], "bits", res[0][0], res[1][0], "logit diff", float((res[0][1] - res[1][1]).abs().max()), "grad diff", gd)
