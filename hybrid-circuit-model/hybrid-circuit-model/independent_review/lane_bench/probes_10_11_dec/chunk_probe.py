"""One update done in chunks of rows (with trailing padding trimmed) gives the whole batch's gradient (CPU, H, turns)."""
import sys

HERE = sys.argv[1]
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import torch  # noqa: E402
import remember as r  # noqa: E402
import turns as tn  # noqa: E402

r.set_data("turns")
vocab = r.vocab_of_text()
NL, _ = r.vocab_ids(vocab)
runs = tn.Turns(r.split_text(r.load_text(r.TEXT))[0], vocab, r.CUT, r.SIL_MAX, r.SIL)
x, y, m = (torch.from_numpy(a) for a in r.make_batch(runs.batch(1, 7, 24), None, NL, False))
net = r.build("H", vocab, 1, "cpu")
net.zero_grad()
whole = net.seq_loss(x, y, m)
whole.backward()
g1 = {n: p.grad.clone() for n, p in net.named_parameters()}
net.zero_grad()
bits, msum = 0.0, m.sum()
for i in range(0, x.shape[0], 8):
    mc = m[i:i + 8]
    Tc = int(mc.sum(0).nonzero().max()) + 1
    part = net.seq_loss(x[i:i + 8, :Tc], y[i:i + 8, :Tc], mc[:, :Tc]) * (mc.sum() / msum)
    part.backward()
    bits = bits + part.detach()
gd = max(float((p.grad - g1[n]).abs().max()) for n, p in net.named_parameters())
print("bits", float(whole), float(bits), "largest gradient difference", gd)
