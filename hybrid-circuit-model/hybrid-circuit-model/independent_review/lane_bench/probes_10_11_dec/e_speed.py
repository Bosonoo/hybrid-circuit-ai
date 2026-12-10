"""Where does circuit E's update time go? One chunk of turns runs, forward + backward, at 2 and 4 steps a character,
on the free card. Then the same with only the circuit's steps (arm A) for comparison."""
import sys, time
import numpy as np, torch

HERE = sys.argv[1]
sys.path.insert(0, HERE)
import remember as rm  # noqa: E402
import talk  # noqa: E402

rm.set_data("turns")
dev = "cuda"
vocab = rm.vocab_of_text()
NL, _ = rm.vocab_ids(vocab)
import turns as tn  # noqa: E402
from lang.chars import load_text, split_text  # noqa: E402
mt, mh = rm.TURNS_SHAPE["turns"]
runs = tn.Turns(split_text(load_text(rm.TEXT))[0], vocab, rm.CUT, rm.SIL_MAX, rm.SIL, max_turns=mt, max_heard=mh)
x, y, m = (torch.from_numpy(a).to(dev) for a in rm.make_batch(runs.batch(1, 5, 128), None, NL, False))
print("batch", tuple(x.shape), flush=True)
for arm in ("A", "E"):
    net = rm.build(arm, vocab, 1, dev)
    for rows in (32, 64, 128):
        for S in (2, 4):
            xs, ys, ms = x[:rows], y[:rows], m[:rows]
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            b = net.seq_loss(xs, ys, ms, S, talk.CHAR_S / S)
            torch.cuda.synchronize(); tf = time.perf_counter() - t
            b.backward()
            torch.cuda.synchronize(); tt = time.perf_counter() - t
            net.zero_grad(set_to_none=True)
            print(f"{arm} rows {rows:3d} S {S}: forward {tf:5.2f} s, forward+backward {tt:5.2f} s, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
