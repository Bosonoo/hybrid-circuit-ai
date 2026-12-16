"""R3G. Shared practice schedule and numerical checks for both families."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_world import World, Schedule, Panels, Goal, fingerprint, order, pools
from gesture_model import Gesture, ARMS, objective, size

BATCH, STEPS = 32, 2400
PROTOCOL = "R3G"
HOME = Path(os.environ.get("CIRCUIT_WORK", Path.home() / "Documents/data/chatgpt-v1/round3")).resolve()
assert not HOME.is_relative_to(HERE)
OUT = HERE / "results"


def save(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(result, allow_nan=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def hardware(dev):
    torch.set_num_threads(2)
    if str(dev).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def checksum(model):
    h = hashlib.blake2b(digest_size=16)
    for tag, v in sorted(model.state_dict().items()):
        h.update(tag.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def clone_signals(pair):
    return tuple(type(x)(*(v.clone() for v in x)) for x in pair)


class Updates:
    def __init__(self, model, example, schedule, device, capture):
        self.model = model
        self.buffers = clone_signals(example)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001,
                                           fused=str(device).startswith("cuda"))
        self.schedule = Schedule(*(torch.tensor(x, device=device) for x in schedule))
        self.graph = None
        if capture:
            temp = torch.cuda.Stream()
            temp.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(temp):
                for _ in range(3):
                    self.differentiate()
            torch.cuda.current_stream().wait_stream(temp)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.differentiate()

    def differentiate(self):
        self.optimizer.zero_grad(set_to_none=True)
        inputs, target = self.buffers
        self.loss = objective(self.model(inputs)[0], target, self.schedule)
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.)

    def train(self, item):
        for a, b in zip(self.buffers, item):
            for to, fr in zip(a, b):
                to.copy_(fr)
        if self.graph is None:
            self.differentiate()
        else:
            self.graph.replay()
        self.optimizer.step()
        return self.loss.detach()


def smoke(dev):
    hardware(dev)
    torch.manual_seed(19054)
    sizes = {k: size(k) for k in ARMS}
    assert max(sizes.values()) <= min(sizes.values()) * 1.01
    a, b = [pools("cpu", h) for h in (False, True)]
    assert len(a[0]) + len(b[0]) == 6**6 and len(b[1]) == 16
    assert set(a[1].tolist()).isdisjoint(b[1].tolist())
    data = World(dev, 1117, False, 2, True)
    example = data.batch(4)
    (text, rgb, repeat), goal = example
    assert torch.equal(text[:4], text[4:]) and torch.equal(repeat[:4], repeat[4:])
    assert torch.equal(rgb[:4, 2:11], rgb[4:, 2:11])
    assert (goal.point[:4, :2] != goal.point[4:, :2]).all()
    assert torch.equal(goal.reverse[:4, [0, 1]], goal.reverse[4:, [1, 0]])
    assert torch.equal(goal.pen[:4, [0, 1]], goal.pen[4:, [1, 0]])
    assert torch.count_nonzero(rgb[:, order(2).pen]) == 0
    checks = {}
    for arm in ARMS:
        model = Gesture(arm).to(dev)
        update = Updates(model, example, data.schedule, dev, dev == "cuda")
        prev = checksum(model)
        value = update.train(example)
        assert torch.isfinite(value) and checksum(model) != prev
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        with torch.no_grad():
            before, state = model(example[0])
            current, chunk = None, []
            for j in range(text.size(1)):
                logits, current = model(Panels(*(a[:, j:j+1] for a in example[0])), current)
                chunk.append(logits)
            error = max(float((x - torch.cat(y, 1)).abs().max()) for x, y in zip(before, zip(*chunk)))
            state_error = float((state - current).abs().max())
            assert max(error, state_error) < (.1 if dev == "cuda" else 1e-4)
            assert float(state.abs().max()) <= 1.000001
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            buf.seek(0)
            copy = Gesture(arm).to(dev)
            copy.load_state_dict(torch.load(buf, map_location=dev, weights_only=True))
            assert checksum(copy) == checksum(model)
            checks[arm] = dict(params=sizes[arm], online_error=error, state_error=state_error)
    return dict(arms=checks, train_codes=len(a[0]), held_codes=len(b[0]), train_names=48, held_names=16)


def fit(arm, seed, dev="cuda", capture=True, model_type=Gesture, protocol=PROTOCOL):
    tag = f"{arm}{seed}"
    model_file = HOME / protocol / (tag + ".pt")
    out_file = OUT / protocol / f"{tag}_fit.json"
    hardware(dev)
    torch.manual_seed(443506 + seed)
    model = model_type(arm).to(dev)
    teacher = World(dev, 74861 + seed, False, 2, False)
    first = teacher.batch(BATCH)
    stats = dict(arm=arm, seed=seed, batch=BATCH, updates=STEPS, torch=str(torch.__version__),
                 weights=sum(p.numel() for p in model.parameters()), curve=[], started=int(time.time()),
                 capture=capture, first=fingerprint((*first[0], *first[1])))
    train = Updates(model, first, teacher.schedule, dev, capture)
    for step in range(1, STEPS + 1):
        data = first if step == 1 else teacher.batch(BATCH)
        loss = train.train(data)
        if step == 1 or step % 200 == 0:
            stats["curve"].append([step, float(loss)])
            if step in [1, 1200, STEPS]:
                print("checkpoint", tag, step, flush=True)
            save(out_file, stats)
    stats["last"] = fingerprint((*data[0], *data[1]))
    stats["model"] = checksum(model)
    stats["ended"] = int(time.time())
    model_file.parent.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), model_file)
    save(out_file, stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["smoke", "fit"])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--runs", nargs="*")
    cli.add_argument("--eager", action="store_true")
    a = cli.parse_args()
    if a.action == "smoke":
        results = smoke(a.device)
        save(OUT / PROTOCOL / f"smoke_{a.device}.json", results)
        print("checks passed")
    else:
        for job in a.runs:
            assert job[:3] in ARMS and job[-1] in "123"
            fit(job[:3], int(job[-1]), a.device, a.device == "cuda" and not a.eager)
