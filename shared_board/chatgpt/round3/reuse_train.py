"""R3IR. Learn named-target competition and when to reuse an action."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reuse_unit import Reuse
from reuse_data import practice, BATCH
from intent_train import fit, restore, checksum, size, HOME

CODE = "R3IR"


def store(name, info):
    dest = HERE/"results"/CODE/(name+".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(info, allow_nan=False, indent=1)+"\n", encoding="utf-8", newline="\n")


def calibrate(tag):
    path = HERE/"results"/"R3I"/(tag+"_practice.json")
    data = json.loads(path.read_text())
    assert data["tag"]==tag
    drives = torch.tensor(data["A"]["original"])[:,3]
    assert drives.shape == (4,) and torch.isfinite(drives).all()
    return drives.mean()


def build(tag):
    def create(family):
        assert tag[0]==family
        net = Reuse(family)
        net.amplitude.copy_(calibrate(tag))
        return net
    return create


def load(tag, dev, path=HOME):
    return restore(tag, dev, path, CODE, Reuse)


def objective(net, ids, data, phys):
    text, y, c, h = data.long().unbind(-1)
    utter = ids[text]
    kind, detector, _ = net.listen(utter)
    hue = detector[...,1:]
    mode = F.nll_loss((kind.flatten(0,1)+1.e-9).log(), y.flatten())
    colours = F.cross_entropy(detector.flatten(0,1), h.flatten())
    out, _ = net.contact(phys[:, :, 0:1], phys[:, :, 1:2])
    target = phys[:, :, 2]
    per = F.binary_cross_entropy_with_logits(out, target, reduction="none")
    pressure = ((1+5*target)*per).mean()
    total = mode + colours + 3*pressure
    row = torch.stack([total.detach(), mode.detach(), colours.detach(), pressure.detach(),
                       (kind.argmax(-1)==y).sum(), (hue.argmax(-1)==c).sum(), c.ge(0).sum(),
                       (out.gt(0)==target.bool()).sum(), target.sum(), (out.gt(0) & target.bool()).sum()])
    return total, row



def smoke(dev):
    torch.manual_seed(481935)
    sizes = [size(Reuse(f)) for f in "CG"]
    assert max(sizes) < 1.01*min(sizes), sizes
    (ids,data,phys), stamp = practice(1,dev,10)
    assert stamp==practice(1,dev,10)[1]
    for f in "CG":
        net = build(f+"1")(f).to(dev)
        with torch.no_grad():
            v = net.start(BATCH)
            utter = ids[data[0,:,:,0].long()]
            predicted, _, end = net.listen(utter)
            assert torch.allclose(predicted.sum(-1),torch.ones_like(predicted[:,:,0]),atol=1.e-5)
            for i in range(3):
                v = net.advance(utter[:,i:i+1],v)
                assert torch.allclose(v[:,net.c:net.c+4],predicted[:,i],atol=.0002)
            assert torch.allclose(end,v[:,:net.c],atol=.0002)
            empty = torch.zeros(4,1024,1,device=dev)
            _,idle = net.contact(empty,empty)
            assert idle.abs().max()<=1.0001
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
        before = checksum(net)
        for i in range(10):
            opt.zero_grad(set_to_none=True)
            loss, row = objective(net,ids,data[i],phys[i])
            assert torch.isfinite(row).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        assert checksum(net)!=before
        print(f, sizes, row[:4].tolist(), stamp, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tags",nargs="*")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--smoke",action="store_true")
    opt=parser.parse_args()
    torch.set_num_threads(1)
    if opt.smoke:
        smoke(opt.device)
    for tag in opt.tags:
        assert tag in {f+s for s in "123" for f in "CG"}
        fit(tag,opt.device,build(tag),practice,objective,store,CODE)
