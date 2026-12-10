"""--seg 8 gives the same loss and gradients as the ordinary per-character path, replayed or not; its card memory and
time for 128 rows of 1-3 turn runs and of 12-turn runs. Arguments: the lane_bench folder."""
import sys, time
import torch
sys.path.insert(0, sys.argv[1])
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
for data, u, rows in (("turns", 5, 128), ("turns12", 3, 128)):
    vocab, x, y, m = batch_of(data, u, rows)
    for S in (2, 4):
        net = rm.build("E", vocab, 1, dev)
        if data == "turns":
            rm.SEG = 0
            b0, g0 = grads(net, x, y, m, S)
        rm.SEG = 8
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
        b1, g1 = grads(net, x, y, m, S)
        torch.cuda.synchronize(); te = time.perf_counter() - t; pe = torch.cuda.max_memory_allocated() / 2**30
        rp = rm.Replay(net)
        rp.zero(); rp.run(x, y, m, S, 1.0)
        torch.cuda.synchronize(); t = time.perf_counter()
        rp.zero(); b2 = float(rp.run(x, y, m, S, 1.0)); torch.cuda.synchronize(); tr = time.perf_counter() - t
        g2 = [p.grad.detach().clone() for p in rp.params]
        pr = torch.cuda.max_memory_allocated() / 2**30
        line = f"{data} {tuple(x.shape)} S={S}: "
        good = abs(b2 - b1) < 1e-6 and rel(g2, g1) < 1e-4
        if data == "turns":
            good &= abs(b1 - b0) < 1e-5 and rel(g1, g0) < 1e-4
            line += f"per character {b0:.6f}, "
        line += (f"seg {b1:.6f}, replayed {b2:.6f}; gradients seg vs per character "
                 f"{rel(g1, g0) if data == 'turns' else float('nan'):.1e}, replayed vs seg {rel(g2, g1):.1e}; "
                 f"seg {te:.2f} s peak {pe:.2f} GB, replayed {tr:.2f} s peak {pr:.2f} GB  {'PASS' if good else 'FAIL'}")
        ok &= good
        print(line, flush=True)
        del net, rp
        torch.cuda.empty_cache()
print("ALL PASS" if ok else "SOMETHING FAILED", flush=True)
