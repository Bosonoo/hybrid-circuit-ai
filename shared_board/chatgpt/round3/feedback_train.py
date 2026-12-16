"""R3F. Train the added currents directly through native CFB answer errors."""
import argparse
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feedback_current import CFB, Modulator, Pulse, TeacherStream, FreeStream, DIM, HOME
from feedback_data import pack, BATCH, WINDOW, UPDATES
from route_train import encode
from long_visit import weights, save, prompt
from word_competition import load_competition
from word_eval import Scoped
from gesture_train import checksum


class Lesson:
    def __init__(self, unit, base, sample, capture):
        self.mod = unit
        self.base = base
        self.buffer = tuple(t.clone() for t in sample)
        self.start = base.initial(BATCH)
        self.state = tuple(v.clone() for v in self.start)
        self.opt = torch.optim.AdamW(unit.parameters(), lr=.002, weight_decay=.0001,
                                     fused=self.state[0].is_cuda)
        self.graph = None
        if capture:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.differentiate()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.differentiate()
            self.stable_grads = tuple(p.grad for p in unit.parameters())

    def differentiate(self):
        self.opt.zero_grad(set_to_none=True)
        x, y, fresh, index, ids = self.buffer
        stimulus = self.mod(ids)
        active = stimulus.index_select(0, index.flatten()).view(WINDOW, BATCH, -1)
        state = self.state
        logits = []
        for code, individual, reset in zip(x.unbind(), active.unbind(), fresh.unbind()):
            use = reset[:, None]
            state = tuple(torch.where(use, a, b) for a, b in zip(self.start, state))
            z, state, _ = self.base.step(Pulse(code, individual), state)
            logits.append(z)
        self.next_state = tuple(p.detach() for p in state)
        out = torch.stack(logits)
        self.loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
        self.loss.backward()
        self.norm = torch.nn.utils.clip_grad_norm_(self.mod.parameters(), 1.)
        self.track = torch.stack((self.loss.detach(), self.norm,
                                  (out.detach().argmax(-1) == y).sum(), y.ge(0).sum()))

    def run(self, data, step, apply=True):
        for dst, src in zip(self.buffer, data, strict=True):
            dst.copy_(src)
        if self.graph is not None:
            self.graph.replay()
        else:
            self.differentiate()
        if apply:
            lr = .002 * (.1 + .45*(1 + math.cos(math.pi * (step-1) / (UPDATES-1))))
            self.opt.param_groups[0]["lr"] = lr
            self.opt.step()
            for dst, src in zip(self.state, self.next_state, strict=True):
                dst.copy_(src)
        return self.track


@torch.inference_mode()
def identity(src, family, model, dev):
    router = load_competition(1, family, dev)
    base = Scoped(src, dev, router)
    net = FreeStream(src, dev, router, model)
    left, right = base.initial(2), net.initial(2)
    index = torch.arange(2, device=dev)
    for q in ("My cat's name is Rex.", "I have two pens.", "What is my cat's name?"):
        ids = encode([q, q], dev)
        net.message(right, index, ids)
        base.message(left, index, ids)
        for token in prompt(q)+[0, 0]:
            code = torch.full((2,), token, device=dev)
            z, left, _ = base.step(code, left)
            w, right, _ = net.step(code, right)
            assert torch.equal(z, w)
        assert all(torch.equal(a, b) for a, b in zip(left, right[:12], strict=True))
    print("initial zero-current parity ok", flush=True)


def run(seed, family, dev, smoke, laptop=False):
    sizes = [sum(p.numel() for p in Modulator(f).parameters()) for f in "CG"]
    assert max(sizes) <= 1.01*min(sizes)
    torch.manual_seed(738159+seed)
    sample_count = 16 if smoke else UPDATES
    data, stamp, stats = pack(seed, sample_count, dev)
    src = weights(seed)
    modulator = Modulator(family).to(dev)
    before = checksum(modulator)
    physical = TeacherStream(src, dev)
    if smoke:
        identity(src, family, modulator, dev)
    started = time.time()
    plan = Lesson(modulator, physical, data[0], dev == "cuda")
    if smoke and dev == "cuda":
        def evaluate():
            v = plan.run(data[0], 1, False).clone()
            return [v, *[p.grad.clone() for p in modulator.parameters()], *[x.clone() for x in plan.next_state]]
        captured = evaluate()
        eager = Lesson(modulator, physical, data[0], False)
        eager.run(data[0], 1, False)
        comparison = [eager.track, *[p.grad for p in modulator.parameters()], *eager.next_state]
        diff = max(float((x-y).abs().max()) for x, y in zip(captured, comparison, strict=True))
        assert diff < 1.e-4, diff
        print("graph versus eager max diff", diff, flush=True)
        # The optimizer must keep the original captured gradient buffers.
        # Recreate for the speed test since eager differentiation changed them.
        for p, g in zip(modulator.parameters(), plan.stable_grads, strict=True):
            p.grad = g
    curve, span = [], []
    last = time.time()
    for step, part in enumerate(data, 1):
        span.append(plan.run(part, step).clone())
        if step == 1 or step % 25 == 0 or step == sample_count:
            info = torch.stack(span).cpu()
            assert torch.isfinite(info).all()
            loss, norm = info[:, :2].mean(0).tolist()
            good, total = [int(t) for t in info[:, 2:].sum(0)]
            record = dict(at=step, n=len(span), ce=loss, grad=norm, right=good, targets=total)
            curve.append(record)
            print(f"{family}{seed} {step}  ce {loss:.5f}  grad {norm:.4f}  {good}/{total}  "
                  f"{(time.time()-last)/len(span):.4f}s/step", flush=True)
            if laptop:
                from local_cooling import cool
                cool()
            span = []
            last = time.time()
    after = checksum(modulator)
    assert before != after
    peak = torch.cuda.max_memory_allocated() if dev == "cuda" else None
    print("changed, peak bytes", peak, "seconds", round(time.time()-started, 2), flush=True)
    if not smoke:
        store = HOME / "R3F"
        store.mkdir(exist_ok=True, parents=True)
        tag = f"{family}{seed}"
        torch.save(modulator.cpu().state_dict(), store / f"{tag}.pt")
        save(f"results/R3F/{tag}_fit.json", dict(family=family, seed=seed, updates=UPDATES,
             settings=dict(clip=1., decay=.0001, lr=.002, min_rate=.0002, batch=BATCH, window=WINDOW,
                           tf32=dev=="cuda", stimulus=DIM), training=stamp, stats=stats,
             parameters=sum(p.numel() for p in modulator.parameters()), initial=before, final=after,
             curve=curve, start=int(started), end=int(time.time()), peak=peak))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["C", "G"])
    parser.add_argument("seed", type=int, choices=[1, 2, 3])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--laptop", action="store_true")
    opt = parser.parse_args()
    torch.set_num_threads(1)
    if opt.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    run(opt.seed, opt.family, opt.device, opt.smoke, opt.laptop)
