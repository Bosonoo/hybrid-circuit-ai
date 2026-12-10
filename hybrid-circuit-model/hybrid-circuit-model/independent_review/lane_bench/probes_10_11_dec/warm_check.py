"""The warm start: one tick at a time from the saved carry (as the ring) == training's window from the same carry;
then four questions answered from warm and from cold."""
import sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import stream as sm
torch.set_num_threads(4)
net, vocab, saved = sm.load(1, "cpu"); net._vocab = vocab
src = sm.Source(vocab); V = net.V
rows = 4
st = [sm.Stream(src, np.random.default_rng([1, i, 77])) for i in range(rows)]
for s_, d in zip(st, saved["streams"][:rows]):
    s_.restore(d)
carry = {k: v[:rows] for k, v in saved["carry"].items()}
xh, xo, y, z = (torch.from_numpy(a) for a in sm.window(st, 400, V))
with torch.no_grad():
    a, _, _ = net.seq(xh, xo, carry)
    sm.WARM = carry
    lv = sm.Live(net, rows, "cpu", 0.5, torch.Generator().manual_seed(1))
    sm.warm_start(lv)
    stt, b = lv.st, []
    for t in range(400):
        stt = net.tick(stt, xh[:, t], xo[:, t]); b.append(stt["lg"])
    b = torch.stack(b, 1)
print("warm ring vs training window, max diff:", float((a - b).abs().max()))
qs = ["What does a cat eat?", "Tell me about elephants.", "What color is a banana?", "Can a duck swim?"]
g = torch.Generator().manual_seed(3)
sm.WARM = saved["carry"]
print("warm:", [r["answer"] for r in sm.ask(net, src, "cpu", qs, 0.5, g)])
sm.WARM = None
print("cold:", [r["answer"] for r in sm.ask(net, src, "cpu", qs, 0.5, g)])
