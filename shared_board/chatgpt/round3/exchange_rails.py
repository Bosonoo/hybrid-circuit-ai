"""R3BR. Give an occupied pair full authority and separate the permissions."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exchange import Controller, State, Workshop, base_model, flux
from exchange_train import checks, fit, settings, size, Practice, prepare, batch, checksum, OUT, HOME

CODE = "R3BR"
SALTS = (627013, 959381)


class Switch(Controller):
    def __init__(self, family):
        super().__init__(family)
        with torch.no_grad():
            self.drive.bias[1] = .45
            self.drive.bias[3] = .4
            self.drive.bias[4] = -.5

    def forward(self, words):
        on = words[..., 0] != 0
        response = self.token(self.letter(words).tanh().flatten(-2))
        pool = self.pool(response)
        score = pool[..., 0]
        candidates = on.unsqueeze(-1) & on.unsqueeze(-2) & self.upper
        pair = (score.unsqueeze(-1)+score.unsqueeze(-2))*2.
        prob = pair.masked_fill(~candidates, -1e4).flatten(-2).softmax(-1).view_as(pair)
        prob = prob * candidates
        # Each unordered pair contributes at most once.
        flow = prob + prob.transpose(-1,-2)
        weights = pool[..., 1:].transpose(-1,-2).masked_fill(~on.unsqueeze(-2), -1e4).softmax(-1)
        signal = self.hear((weights @ response).flatten(-2))
        gain = 2. if self.training else 4.
        return flow, (gain*self.drive(signal)).sigmoid()


def recognized(addresses, load, pair):
    # Evidence is the weakest member of a 4-head address. Tiny residuals
    # cannot enable the operation. Above .30 stronger writes have no extra
    # privilege. Normalize after inhibition, over *unordered* pairs.
    support = (addresses @ load).squeeze(-1).amin(1)
    on = ((support - .1) * 5.).clamp(0., 1.)
    weights = pair * on.unsqueeze(-1) * on.unsqueeze(-2)
    mass = .5*weights.sum((-1,-2))
    return weights/mass[:, None, None].clamp_min(1.e-6), (mass*1.e6).clamp(0.,1.)


class Rails(Workshop):
    def advance(self, st, inputs, pair, mode, addresses, limit):
        key, value, hear, see = inputs
        old, preview = st
        sensed = self.body.update(old, key, value, hear, see)
        image = old.links[..., :16]
        load = old.links[..., -1:]
        live_pair, exists = recognized(addresses, load, pair)
        delta = limit*flux(image, addresses, live_pair, torch.ones_like(load))
        ordinary, propose, commit, refresh, use = mode[:, :, None, None, None].unbind(1)
        enable = propose*exists[:,None,None,None]
        # Prior simultaneous or adjacent word/gesture evidence. A single
        # noisy head should not by itself change what has been learned.
        together = hear*see + hear*(1-see)*old.eligible_visual + see*(1-hear)*old.eligible_word
        evidence = ((together.mean(1)-.35)*8.).clamp(0.,1.)[:, None, None, None]
        charge = ordinary*evidence
        incoming = torch.lerp(old.links, sensed.links, charge*(1-enable))
        # Convex sum of incoming, retained and exchanged values. Do not
        # re-multiply the exchange by occupancy. Write no spelling or
        # presence into the imagined field.
        updated = incoming[..., :16] + (enable*commit)*delta
        live = torch.cat((updated, incoming[..., 16:]), -1)
        mirrored = torch.lerp(preview, sensed.links[..., :16], refresh*charge)
        temporary = torch.lerp(mirrored, image+delta, enable)
        served = torch.lerp(image, preview, use)
        current = torch.cat((served, old.links[..., 16:]), -1)
        e = (ordinary*(1-enable))[:, :, 0, 0]
        other = sensed._replace(links=live, eligible_word=sensed.eligible_word*e,
                                eligible_visual=sensed.eligible_visual*e)
        return current, State(other, temporary)


def create(tag, device, train=False, code=CODE):
    with torch.no_grad():
        body = base_model(tag, "cpu", "D").to(device)
    torch.manual_seed(918311+int(tag[-1]))
    listener = Switch(tag[0]).to(device)
    if not train:
        record = json.loads((OUT/code/f"{tag}_fit.json").read_text(encoding="utf-8"))
        listener.load_state_dict(torch.load(HOME/code/f"{tag}.pt", map_location=device, weights_only=True))
        assert checksum(listener)==record["model"] and checksum(body)==record["body"]
    return Rails(body, listener).train(train)


def smoke(dev):
    torch.manual_seed(612579)
    addr = torch.eye(3, device=dev).expand(2,4,3,3)
    load = torch.full((2,4,3,1),.7,device=dev)
    load[0,0,0] = .07
    load[1,2,2] = 0.
    pair = (1-torch.eye(3,device=dev)).expand(2,3,3)/3.
    active, present = recognized(addr, load, pair)
    assert present.min()==1 and (active.sum((1,2))==2).all()
    x = torch.rand(2,4,3,16,device=dev)*2-1
    delta = flux(x, addr, active, torch.ones_like(load))
    assert torch.allclose((x+delta)[0],x[0,:, [0,2,1]])
    assert torch.allclose((x+delta)[1],x[1,:, [1,0,2]])
    y = x+delta
    assert torch.allclose(y+flux(y,addr,active,torch.ones_like(load)), x)
    withheld, no = recognized(addr, load*0., pair)
    assert withheld.count_nonzero()==0 and no.count_nonzero()==0
    sizes = [size(Switch(f)) for f in "CG"]
    assert max(sizes)<1.01*min(sizes)
    words, cards, data, stamp = prepare(1, dev, 2)
    examples = batch(words, cards, data[0])
    for family in "CG":
        model = create(family+"PE1", dev, True)
        print("preflight", family, sizes, checks(model, examples), flush=True)
        old, fixed = checksum(model.control), checksum(model.body)
        trainer = Practice(model, *examples, capture=dev=="cuda")
        value = trainer.update(*examples)
        assert torch.isfinite(value).all()
        assert checksum(model.control)!=old and checksum(model.body)==fixed
        assert all(p.grad is None for p in model.body.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.control.parameters())
        print("smoke", family, stamp, value.tolist(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("fit", "smoke", "test", "report", "audit"))
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--jobs", nargs="+", default=[f+"PE"+s for s in "123" for f in "CG"])
    cli.add_argument("--eager", action="store_true")
    opt = cli.parse_args()
    settings()
    assert set(opt.jobs) <= {f+"PE"+s for s in "123" for f in "CG"}
    if opt.task=="smoke":
        smoke(opt.device)
    elif opt.task=="fit":
        for tag in opt.jobs:
            fit(tag, opt.device, not opt.eager, CODE, create)
    elif opt.task=="test":
        from exchange_test import run
        run(opt.jobs, opt.device, code=CODE, factory=create, salts=SALTS)
    elif opt.task=="audit":
        from exchange_practice import audit
        for tag in opt.jobs:
            audit(tag, CODE, create)
    else:
        from exchange_report import report
        report(CODE, SALTS)
