"""Replay by pieces (remember.py --graph, 11 Dec 8:35 am) gives the loss and gradients of learning through the whole
run: 1-3 turn batch against the ordinary per-character path, steps a character 2, 4, then 2 again (the recordings
share memory); 12-turn batch against --seg 8 (itself checked equal by seg_check.py). Times, card memory, and the
process's own memory. Argument: the lane_bench folder."""
import os, sys, time
import torch
sys.path.insert(0, sys.argv[1])
import remember as rm  # noqa: E402
import talk  # noqa: E402
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
dev = "cuda"
try:
    import psutil
    ram = lambda: psutil.Process(os.getpid()).memory_info().rss / 2**30  # noqa: E731
except ImportError:
    ram = lambda: float("nan")  # noqa: E731


def batch_of(data, u, rows):
    rm.set_data(data)
    vocab = rm.vocab_of_text()
    NL, _ = rm.vocab_ids(vocab)
    mt, mh = rm.TURNS_SHAPE[data]
    runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
    x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(1, u, 128), None, NL, False))
    Tc = int(m[:rows].sum(0).nonzero().max()) + 1
    return vocab, x[:rows, :Tc], y[:rows, :Tc], m[:rows, :Tc]


def eager(net, x, y, m, S, seg):
    rm.SEG = seg
    for p in net.parameters():
        p.grad = None
    b = net.seq_loss(x, y, m, S, talk.CHAR_S / S)
    b.backward()
    rm.SEG = 0
    return float(b), [p.grad.detach().clone() for p in net.parameters() if p.requires_grad]


def rel(ga, gb):
    return max(float((a - b).abs().max() / (b.abs().max() + 1e-30)) for a, b in zip(ga, gb))


ok = True
for data, u, seg, Ss in (("turns", 5, 0, (2, 4, 2)), ("turns12", 3, 8, (2, 4))):
    vocab, x, y, m = batch_of(data, u, 128)
    net = rm.build("E", vocab, 1, dev)
    ref = {S: eager(net, x, y, m, S, seg) for S in sorted(set(Ss))}
    rp = rm.Replay(net)
    for S in Ss:
        rp.zero()
        rp.run(x, y, m, S, 0.7)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        rp.zero()
        b = float(rp.run(x, y, m, S, 0.7))
        torch.cuda.synchronize(); tr = time.perf_counter() - t
        gr = [p.grad.detach().clone() / 0.7 for p in rp.params]
        b0, g0 = ref[S]
        d = rel(gr, g0)
        good = abs(b - b0) < 1e-5 and d < 1e-4
        ok &= good
        print(f"{data} {tuple(x.shape)} S={S}: whole run {b0:.6f}, pieces {b:.6f}; gradients {d:.1e}; "
              f"{tr:.2f} s an update, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
              f"process memory {ram():.2f} GB  {'PASS' if good else 'FAIL'}", flush=True)
    del net, rp
    torch.cuda.empty_cache()
print("ALL PASS" if ok else "SOMETHING FAILED", flush=True)
