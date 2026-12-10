"""Checks for remember.py's --graph (11 Dec, 7:50 am), circuit E on the card:
1. on runs of 1-3 turns (at most 256 notes): the new code's loss and gradients equal the code before the change
   (remember_before_graph.py, kept in the scratch folder), and the replayed update equals the ordinary one;
2. on runs of up to 12 turns (more than 256 notes, so the ring wraps): replayed = ordinary, 32 rows;
3. training's numbers on such a run equal stepping one character at a time with the talking ring (256 notes).
Arguments: the lane_bench folder, the scratch folder."""
import sys, time
import torch

HERE, SCRATCH = sys.argv[1], sys.argv[2]
sys.path.insert(0, HERE)
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402

dev = "cuda"


def batch_of(data, u, rows):
    rm.set_data(data)
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    mt, mh = rm.TURNS_SHAPE[data]
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(1, u, 128), None, NL, False))
    return vocab, x[:rows], y[:rows], m[:rows]


def grads(net, x, y, m, S):
    for p in net.parameters():
        p.grad = None
    b = net.seq_loss(x, y, m, S, talk.CHAR_S / S)
    b.backward()
    return float(b), [p.grad.detach().clone() for p in net.parameters() if p.requires_grad]


def rel(ga, gb):
    return max(float((a - b).abs().max() / (b.abs().max() + 1e-30)) for a, b in zip(ga, gb))


ok = True
# 1. runs of 1-3 turns
vocab, x, y, m = batch_of("turns", 5, 128)
notes = int((x >= 0).sum(1).max())
print(f"1. turns batch {tuple(x.shape)}, at most {notes} notes in a row", flush=True)
sys.path.insert(0, SCRATCH)
import remember_before_graph as old  # noqa: E402
old.set_data("turns")
for S in (2, 4):
    net_old = old.build("E", vocab, 1, dev)
    b_old, g_old = grads(net_old, x, y, m, S)
    net = rm.build("E", vocab, 1, dev)
    b_new, g_new = grads(net, x, y, m, S)
    d_code = rel(g_new, g_old)
    rp = rm.Replay(net)
    rp.zero()
    b_rep = float(rp.run(x, y, m, S, 1.0))
    g_rep = [p.grad.detach().clone() for p in rp.params]
    torch.cuda.synchronize(); t = time.perf_counter()
    rp.zero(); rp.run(x, y, m, S, 1.0); torch.cuda.synchronize()
    t_rep = time.perf_counter() - t
    t = time.perf_counter(); grads(net, x, y, m, S); torch.cuda.synchronize()
    t_eager = time.perf_counter() - t
    d_rep = rel(g_rep, g_new)
    good = abs(b_new - b_old) < 1e-6 and d_code < 1e-5 and abs(b_rep - b_new) < 1e-6 and d_rep < 1e-4
    ok &= good
    print(f"   S={S}: loss before {b_old:.6f}, now {b_new:.6f}, replayed {b_rep:.6f}; gradients now vs before "
          f"{d_code:.1e}, replayed vs ordinary {d_rep:.1e}; ordinary {t_eager:.2f} s, replayed {t_rep:.2f} s  "
          f"{'PASS' if good else 'FAIL'}", flush=True)
    del net_old, net, rp
    torch.cuda.empty_cache()

# 2. runs of up to 12 turns, 32 rows
vocab12, x, y, m = batch_of("turns12", 3, 32)
notes = int((x >= 0).sum(1).max())
print(f"2. turns12 batch {tuple(x.shape)}, at most {notes} notes in a row (ring {rm.NOTES})", flush=True)
torch.cuda.reset_peak_memory_stats()
net = rm.build("E", vocab12, 1, dev)
S = 2
t = time.perf_counter()
b_new, g_new = grads(net, x, y, m, S)
torch.cuda.synchronize(); t_eager = time.perf_counter() - t
peak_eager = torch.cuda.max_memory_allocated() / 2**30
rp = rm.Replay(net)
rp.zero(); rp.run(x, y, m, S, 1.0)
torch.cuda.synchronize(); t = time.perf_counter()
rp.zero(); b_rep = float(rp.run(x, y, m, S, 1.0)); torch.cuda.synchronize()
t_rep = time.perf_counter() - t
g_rep = [p.grad.detach().clone() for p in rp.params]
d_rep = rel(g_rep, g_new)
good = abs(b_rep - b_new) < 1e-6 and d_rep < 1e-4
ok &= good
print(f"   loss {b_new:.6f}, replayed {b_rep:.6f}; gradients {d_rep:.1e}; ordinary {t_eager:.2f} s (peak "
      f"{peak_eager:.2f} GB), replayed {t_rep:.2f} s (peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB)  "
      f"{'PASS' if good else 'FAIL'}", flush=True)

# 3. training's numbers = stepping with the talking ring, on 4 of those rows
with torch.no_grad():
    xs, ys, ms = x[:4], y[:4], m[:4]
    _, lg = net.seq_loss(xs, ys, ms, 4, talk.CHAR_S / 4, ckpt=False, want_logits=True)
    P = net.physical()
    st = net.start(4)                               # the talking ring: NOTES notes
    out = []
    for t_ in range(xs.shape[1]):
        st = net.char(st, xs[:, t_], 4, talk.CHAR_S / 4, P)
        out.append(net.logits(st))
    lg2 = torch.stack(out, 1)
    d = float(((lg - lg2).abs() * ms[..., None]).max())
good = d < 1e-4
ok &= good
print(f"3. training vs stepping with the talking ring, {int((xs >= 0).sum(1).max())} notes: largest logit difference "
      f"{d:.1e}  {'PASS' if good else 'FAIL'}", flush=True)
print("ALL PASS" if ok else "SOMETHING FAILED", flush=True)
