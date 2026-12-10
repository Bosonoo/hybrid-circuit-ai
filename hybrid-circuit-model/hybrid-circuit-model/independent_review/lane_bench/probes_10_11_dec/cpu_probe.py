"""Where does a --device cpu run touch the card? Timestamps each stage; dumps all stacks every 30 s."""
import faulthandler
import os
import sys
import time

LOG = sys.argv[1]
HERE = sys.argv[2]
f = open(LOG, "w", buffering=1)
faulthandler.dump_traceback_later(30, repeat=True, file=f)
t0 = time.time()


def say(s):
    f.write(f"{time.time() - t0:7.1f}s {s}\n")


say("start")
import torch  # noqa: E402
say(f"torch imported {torch.__version__}; cuda initialized? {torch.cuda.is_initialized()}")
torch.set_num_threads(4)
x = torch.randn(256, 256)
say(f"cpu matmul ok {float((x @ x).sum()):.1f}")
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import remember as r  # noqa: E402
say(f"remember imported; cuda initialized? {torch.cuda.is_initialized()}")
r.set_data("converse")
r.BUCKET = True
vocab = r.vocab_of_text()
say(f"vocab {vocab.size}")
net = r.build("H", vocab, 99, "cpu")
say(f"built H; cuda initialized? {torch.cuda.is_initialized()}")
NL, _ = r.vocab_ids(vocab)
tr, held = r.records(vocab)
say(f"records {len(tr)}")
import numpy as np  # noqa: E402
rows = r.batch_rows(tr, 99, 0, len(tr) // 128, 128)
xb, yb, mb = (torch.from_numpy(a) for a in r.make_batch(rows, np.random.default_rng(1), NL))
say(f"batch {tuple(xb.shape)}")
opt = torch.optim.Adam(net.parameters(), lr=0.002)
for k in range(3):
    t = time.time()
    bits = net.seq_loss(xb, yb, mb, 4, 0.005)
    opt.zero_grad()
    bits.backward()
    opt.step()
    say(f"update {k}: {time.time() - t:.2f} s, bits {float(bits.detach()):.3f}; cuda initialized? {torch.cuda.is_initialized()}")
A = r.build("E", vocab, 99, "cpu")
say("built E")
optA = torch.optim.Adam(A.parameters(), lr=0.02)
for k in range(2):
    t = time.time()
    bits = A.seq_loss(xb, yb, mb, 4, 0.005)
    optA.zero_grad()
    bits.backward()
    optA.step()
    say(f"E update {k}: {time.time() - t:.2f} s, bits {float(bits.detach()):.3f}; cuda initialized? {torch.cuda.is_initialized()}")
say("done")
faulthandler.cancel_dump_traceback_later()
