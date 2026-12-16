"""R3I. Practice only. Final settings are fixed before any task measurement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from intent_unit import MotorIntent
from intent_practice import STEPS, BATCH, material

HOME = Path(os.environ.get("CIRCUIT_WORK", Path.home()/"Documents/data/chatgpt-v1/round3")).resolve()
assert not HOME.is_relative_to(HERE)


def store(name, info):
    dest = HERE / "results" / "R3I" / (name + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(info, allow_nan=False, indent=1)+"\n", encoding="utf-8", newline="\n")


def checksum(net):
    stamp = hashlib.blake2b(digest_size=16)
    for name, t in sorted(net.state_dict().items()):
        stamp.update(name.encode()+t.detach().cpu().numpy().tobytes())
    return stamp.hexdigest()


def restore(tag, dev, path=HOME, code="R3I", architecture=MotorIntent):
    unit = architecture(tag[0])
    unit.load_state_dict(torch.load(path / code / (tag+".pt"), weights_only=True, map_location="cpu"))
    row = json.loads((HERE / "results" / code / (tag+"_fit.json")).read_text())
    if row["final"] != checksum(unit):
        raise ValueError("Unexpected live weights")
    return unit.to(dev).eval()


def learn(net, ids, data, phys):
    text, y, c = data.long().unbind(-1)
    utter = ids[text]
    raw, _ = net.listen(utter)
    kind, hue = raw.split((4, 3), -1)
    mode = F.cross_entropy(kind.flatten(0, 1), y.flatten())
    colours = F.cross_entropy(hue.flatten(0, 1), c.flatten())
    out, _ = net.contact(phys[:, :, 0:1], phys[:, :, 1:2])
    target = phys[:, :, 2]
    per = F.binary_cross_entropy_with_logits(out, target, reduction="none")
    pressure = ((1+5*target)*per).mean()
    total = mode + colours + 3*pressure
    row = torch.stack([total.detach(), mode.detach(), colours.detach(), pressure.detach(),
                       (kind.argmax(-1)==y).sum(), (hue.argmax(-1)==c).sum(), c.ge(0).sum(),
                       (out.gt(0)==target.bool()).sum(), target.sum(), (out.gt(0) & target.bool()).sum()])
    return total, row


def size(net):
    return sum(p.numel() for p in net.parameters())


def smoke(dev):
    torch.manual_seed(533871)
    sizes = [size(MotorIntent(a)) for a in "CG"]
    assert max(sizes) < 1.01*min(sizes), sizes
    (ids, data, phys), key = material(1, dev, 10)
    assert key == material(1, dev, 10)[1]
    for a in "CG":
        net = MotorIntent(a).to(dev)
        v = net.start(BATCH)
        utter = ids[data[0, :, :, 0].long()]
        with torch.no_grad():
            output, end = net.listen(utter)
            for t in range(3):
                v = net.advance(utter[:, t:t+1], v)
            err = (v[:, :net.c]-end).abs().max()
            course = phys[0]
            z, w = net.contact(course[:, :, :1], course[:, :, 1:2])
            one, rows = None, []
            for j in range(course.shape[1]):
                u, one = net.contact(course[:, j:j+1, :1], course[:, j:j+1, 1:2], one)
                rows.append(u)
            err = max(float(err), float((torch.cat(rows, 1)-z).abs().max()), float((one-w).abs().max()))
            assert err < (.03 if dev == "cuda" else .0001)
            empty = torch.zeros(4, 1024, 1, device=dev)
            _, idle = net.contact(empty, empty)
            assert idle.abs().max() <= 1.00001
        old = checksum(net)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
        start = time.time()
        for j in range(10):
            opt.zero_grad(set_to_none=True)
            loss, _ = learn(net, ids, data[j], phys[j])
            loss.backward()
            assert torch.isfinite(loss)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        assert old != checksum(net)
        print("ok", a, size(net), err, "seconds per update", (time.time()-start)/10, flush=True)


def fit(tag, dev, architecture=MotorIntent, factory=material, objective=learn, writer=store, code="R3I"):
    s = int(tag[1])
    torch.manual_seed(290179+s)
    net = architecture(tag[0]).to(dev)
    old = checksum(net)
    (ids, data, phys), key = factory(s, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    stats, block = [], []
    start = time.time()
    for i in range(1, STEPS+1):
        opt.zero_grad(set_to_none=True)
        loss, row = objective(net, ids, data[i-1], phys[i-1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        block.append(row)
        if i==1 or i%50==0:
            table = torch.stack(block).cpu()
            assert torch.isfinite(table).all()
            a, b, c, d = table[:, :4].mean(0).tolist()
            count = [int(v) for v in table[:, 4:].sum(0)]
            stats.append(dict(step=i, updates=len(block), total=a, action=b, target=c, pressure=d,
                              kind_hits=count[0], colour_hits=count[1], colour_n=count[2],
                              pressure_hits=count[3], down_n=count[4], down_hits=count[5]))
            block = []
            if i==1 or i%200==0:
                print(tag, i, round(a, 5), round(time.time()-start, 1), flush=True)
    after = checksum(net)
    assert after != old
    folder = HOME / code
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), folder / (tag+".pt"))
    writer(tag+"_fit", dict(tag=tag, updates=STEPS, batch=BATCH, training=key, parameters=size(net),
                            initial=old, final=after, started=int(start), ended=int(time.time()), curve=stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="*")
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    if opt.smoke:
        smoke(opt.device)
    else:
        for tag in opt.tags:
            assert tag in ("C1","G1","C2","G2","C3","G3")
            fit(tag, opt.device)
