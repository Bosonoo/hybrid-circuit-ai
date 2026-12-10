"""Check (CPU): H stepping one character at a time equals the training's seq_loss logits on runs of turns longer
than the 256-note ring (turns12), with the new copy window; and the run shapes of turns12."""
import sys

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
sys.argv = ["remember.py"]
import remember as r  # noqa: E402
import turns as tn  # noqa: E402

torch.set_num_threads(3)
dev = "cpu"
r.set_data("turns12")
vocab = r.vocab_of_text()
NL, _ = r.vocab_ids(vocab)
mt, mh = r.TURNS_SHAPE["turns12"]
runs = tn.Turns(r.split_text(r.load_text(r.TEXT))[0], vocab, r.CUT, r.SIL_MAX, r.SIL, max_turns=mt, max_heard=mh)
made = [runs.one(np.random.default_rng(9000 + i)) for i in range(2000)]
heard = [int((s != r.SIL).sum()) for s, _ in made]
lens = [len(s) for s, _ in made]
nt = [len(said) for _, said in made]
print("turns a run:", {k: sum(n == k for n in nt) for k in range(1, 13)})
print(f"heard: max {max(heard)}, mean {np.mean(heard):.0f}; over 256 heard: {np.mean([h > 256 for h in heard]):.0%}; "
      f"steps: mean {np.mean(lens):.0f}, max {max(lens)}")
fol = [f for _, said in made for _, _, f in said[1:]]
print(f"follow-ups among later turns: {np.mean(fol):.1%}")
# the old shape is unchanged (same runs from the same seeds)
r.set_data("turns")
old = tn.Turns(r.split_text(r.load_text(r.TEXT))[0], vocab, r.CUT, r.SIL_MAX, r.SIL)
same = all(np.array_equal(old.one(np.random.default_rng(5000 + i))[0], tn.Turns.one(old, np.random.default_rng(5000 + i))[0])
           for i in range(50))
print("turns (3, 256) unchanged by the new arguments:", same and old.max_turns == 3 and old.max_heard == 256)

long = sorted([s for s, _ in made if (s != r.SIL).sum() > 400], key=len)[:3]
x, y, m = (torch.from_numpy(a).to(dev) for a in r.make_batch(long, None, NL, False))
net = r.build("H", vocab, 1, dev)
with torch.no_grad():
    _, lg = net.seq_loss(x, y, m, 4, 0.005, ckpt=False, want_logits=True)
st = r.Stepper(net, x.shape[0], dev)
diff = 0.0
for t in range(x.shape[1]):
    st.feed(x[:, t])
    diff = max(diff, float((st.logits() - lg[:, t]).abs().max()))
print(f"H stepping vs training on {x.shape[0]} runs of {[int((s != r.SIL).sum()) for s in long]} heard characters, "
      f"{x.shape[1]} steps: largest difference {diff:.2e}  ->  {'PASS' if diff < 1e-3 else 'FAIL'}")
# without the window the two would differ: show it, so the check can fail
r.NOTES, keep = 10 ** 6, r.NOTES
with torch.no_grad():
    _, lg2 = net.seq_loss(x, y, m, 4, 0.005, ckpt=False, want_logits=True)
r.NOTES = keep
print(f"(without the window, training differs from stepping by {float((lg2 - lg).abs().max()):.2e})")
