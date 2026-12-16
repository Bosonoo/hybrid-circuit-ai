"""R3B. Train from requested pointing alone and retain the final controller."""
import argparse
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exchange import Packet, Controller, create, flux
from exchange_world import prepare, batch, BATCH, STEPS
from gesture_train import HOME, OUT, checksum, save
from gesture_world import fingerprint


def settings():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def size(layer):
    return sum(p.numel() for p in layer.parameters() if p.requires_grad)


class Practice:
    def __init__(self, model, example, targets, capture):
        self.net = model
        self.inputs = Packet(*(t.clone() for t in example))
        self.targets = targets.clone()
        self.optimizer = torch.optim.AdamW(model.control.parameters(), lr=.003,
                                            weight_decay=.0001, fused=targets.is_cuda)
        self.graph = None
        if capture:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.differentiate()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.differentiate()

    def differentiate(self):
        self.optimizer.zero_grad(set_to_none=True)
        logits, _ = self.net(self.inputs, train_point=True)
        loss = F.cross_entropy(logits.flatten(0, 1)/4., self.targets.flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.net.control.parameters(), 2.)
        self.row = torch.stack((loss.detach(), grad, (logits.detach().argmax(-1)==self.targets).sum(),
                                self.targets.ge(0).sum()))

    def update(self, pack, targets):
        for x,y in zip(self.inputs, pack, strict=True):
            x.copy_(y)
        self.targets.copy_(targets)
        if self.graph is None:
            self.differentiate()
        else:
            self.graph.replay()
        self.optimizer.step()
        return self.row.clone()


@torch.no_grad()
def checks(model, sample):
    pack, y = sample
    full, end = model(pack)
    logits, _ = model(pack, train_point=True)
    assert float((logits-full.point).abs().max()) < 1.e-4
    assert y.ge(0).sum().item()==BATCH*9 and y.max()==2
    prior, pieces = None, []
    for v in zip(*(t.split(1,1) for t in pack)):
        one, prior = model(Packet(*v), prior)
        pieces.append(one)
    err = max(float((torch.cat(part,1)-target).abs().max()) for part,target in zip(zip(*pieces), full))
    bound = max(float((x-z).abs().max()) for x,z in zip((*prior.body, prior.preview), (*end.body, end.preview)))
    assert err < .02 and bound < .002, (err, bound)
    assert max(float(t.abs().max()) for t in (*end.body, end.preview)) <= 1.0001
    return dict(replay=err, state=bound)


def smoke(dev):
    torch.manual_seed(612579)
    sizes = [size(Controller(f)) for f in "CG"]
    assert max(sizes) < 1.01*min(sizes)
    x = torch.rand(6,4,4,16, device=dev)*2-1
    source = torch.eye(4,device=dev).expand(6,4,4,4)
    present = torch.ones(6,4,4,1,device=dev)
    pair = torch.zeros(6,4,4,device=dev)
    pair[:,0,2] = pair[:,2,0] = 1.
    proposed = x + flux(x, source, pair, present)
    assert torch.allclose(proposed, x[:, :, [2,1,0,3]])
    y = proposed + flux(proposed, source, pair, present)
    assert torch.allclose(x, y)
    present[:, :, 0] = 0.
    assert torch.equal(flux(x, source, pair, present), torch.zeros_like(x))
    words, cards, data, stamp = prepare(1, dev, 2)
    examples = batch(words, cards, data[0])
    row = words.words[int(data[0][0][0, 0])]
    assert torch.equal(examples[0].tokens[0,0], row)
    for family in "CG":
        model = create(family+"PE1", dev, True)
        print("preflight", family, sizes, checks(model, examples), flush=True)
        old = checksum(model.control)
        before = checksum(model.body)
        step = Practice(model, *examples, capture=dev=="cuda")
        value = step.update(*examples)
        assert torch.isfinite(value).all()
        assert checksum(model.control)!=old and checksum(model.body)==before
        assert all(p.grad is None for p in model.body.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.control.parameters())
        print("smoke", family, stamp, value.tolist(), flush=True)


def fit(tag, dev, capture=True, code="R3B", factory=create, material=prepare, learner=Practice,
        steps=STEPS):
    started = int(time.time())
    s = int(tag[-1])
    model = factory(tag, dev, True)
    old, fixed = checksum(model.control), checksum(model.body)
    words, cards, data, stamp = material(s, dev, steps)
    sample = batch(words, cards, data[0])
    check = checks(model, sample)
    trainer = learner(model, *sample, capture=dev=="cuda" and capture)
    first = fingerprint((*sample[0], sample[1]))
    curve, rows = [], []
    for step, item in enumerate(data, 1):
        obs, y = sample if step == 1 else batch(words, cards, item)
        rows.append(trainer.update(obs, y))
        if step==1 or step%50==0:
            values = torch.stack(rows).cpu()
            assert torch.isfinite(values).all()
            cost, grad = values[:, :2].mean(0).tolist()
            correct, total = [int(x) for x in values[:, 2:].sum(0)]
            curve.append(dict(at=step, updates=len(rows), loss=cost, norm=grad, hits=correct, total=total))
            rows = []
            if step==1 or step%300==0:
                print(tag, step, correct, total, round(cost, 4), int(time.time())-started, flush=True)
    after = checksum(model.control)
    assert fixed == checksum(model.body) and old!=after
    folder = HOME/code
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.control.cpu().state_dict(), folder/(tag+".pt"))
    save(OUT/code/(tag+"_fit.json"), dict(tag=tag, practice=stamp, seed=s, model=after, initial=old,
         body=fixed, updates=steps, batch=BATCH, parameters=size(model.control), check=check,
         first=first, last=fingerprint((*obs,y)), curve=curve, started=started, ended=int(time.time())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("fit", "smoke"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--jobs", nargs="+")
    cli.add_argument("--eager", action="store_true")
    opt = cli.parse_args()
    settings()
    if opt.task=="smoke":
        smoke(opt.device)
    else:
        for tag in opt.jobs:
            assert tag[:-1] in ("CPE","GPE") and tag[-1] in "123"
            fit(tag, opt.device, not opt.eager)
