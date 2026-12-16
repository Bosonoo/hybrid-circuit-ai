"""R3B. Two possible teaching histories, same words and same scene."""
import argparse
from collections import namedtuple
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exchange import Packet, State, create
from exchange_train import settings
from exchange_world import Book, Cards, unique, PAIRS, SIDE
from gesture_train import OUT, checksum, save
from gesture_world import Panels, pools, fingerprint

SALTS = (483527, 258279)
WORLDS = 128
Record = namedtuple("Record", "packet ask truth proof depth hypothetical")


def testset(book, salt, depth, fresh, b=WORLDS):
    """Same utterances, same scene and sampling noise. Only the initial
    pointer marks differ between twins. All hidden identities stay here.
    """
    r = np.random.default_rng([salt, depth, int(fresh)])
    cards = Cards("cpu", salt+depth*2+int(fresh), True)
    names = unique(r, book.size, b)
    all_forms, letters = pools("cpu", True)
    shapes = all_forms[unique(r, len(all_forms), b)]
    assignment = np.tile(np.arange(3), (2*b, 1))
    assignment[b:, :2] = np.array([1, 0])
    row = np.arange(2*b)
    index = np.arange(b)
    none = np.full(2*b, -1)
    twice = lambda x: np.concatenate([x, x])
    messages, hints, blank = [], [], []
    ask, targets = {}, {}
    originals = assignment.copy()

    def add(task, noun, second=None, mark=none, hidden=False, topic=None, outcome=None):
        a = names[index, noun]
        x = a if second is None else names[index, second]
        if topic:
            ask.setdefault(topic, []).append(len(messages))
            targets.setdefault(topic, []).append(outcome.copy())
        messages.append(book.code(task, a, x, r))
        hints.append(np.array(mark, copy=True))
        blank.append(hidden)

    def trade(a, x):
        i, j = twice(a), twice(x)
        assignment[row,i], assignment[row,j] = assignment[row,j], assignment[row,i]

    order = r.random((b,3)).argsort(1)
    for t in range(3):
        key = order[:, t]
        add("teach", key, mark=assignment[row,twice(key)])
    path = PAIRS[r.integers(6, size=(depth,b))]
    # A distracting request occurs before each pair of genuine trades.
    for j,(a,x) in enumerate(path.transpose(0,2,1)):
        if j%2==0:
            i,k = PAIRS[r.integers(6,size=b)].T
            add("keep", i, k)
        add("trade", a, x)
        trade(a, x)
    # Score all three target choices, then reverse spelling and drawing.
    visit = r.random((b,3)).argsort(1)
    for t in range(3):
        j = visit[:,t]
        add("where", j, topic="point", outcome=assignment[row,twice(j)])
    for t in range(3):
        j = visit[:, t]
        expected = assignment.argsort(1)[row,twice(j)]
        add("name", 0, mark=twice(j), topic="reverse", outcome=expected)
    for t in range(3):
        j = visit[:, t]
        add("pen", j, hidden=True, topic="pen", outcome=assignment[row,twice(j)])
    a,x = PAIRS[r.integers(6,size=b)].T
    add("think", a, x)
    # First ask a real question, then a hypothetical one, then real again.
    add("where", a, topic="real", outcome=assignment[row,twice(a)])
    add("preview", a, topic="possible", outcome=assignment[row,twice(x)])
    add("where", a, topic="after", outcome=assignment[row,twice(a)])
    # The imagined operation is excluded from the reverse replay.
    for a,x in path[::-1].transpose(0,2,1):
        add("trade", x, a)
        trade(x, a)
    assert np.array_equal(assignment, originals)
    for t in range(3):
        j = visit[:, t]
        add("where", j, topic="undo", outcome=assignment[row,twice(j)])
    text = torch.from_numpy(twice(np.stack(messages, 1)))
    markers = torch.from_numpy(np.stack(hints, 1)).long()
    steps = len(messages)
    rgb, positions = cards.draw(shapes, torch.full((b, steps), -1, dtype=torch.long))
    view = rgb.reshape(b,steps,SIDE,3,SIDE,3).transpose(2,3).repeat(2,1,1,1,1,1)
    mapping = positions.repeat(2,1,1)
    edge = (mapping.argsort(-1) == markers[...,None])[...,None,None,None]
    view.add_(edge * cards.world.border).clamp_(0.,1.)
    view[:, torch.tensor(blank)] = 0
    image = view.transpose(2,3).reshape(2*b,steps,SIDE,3*SIDE,3)
    assert torch.equal(image[:b,3:], image[b:,3:])
    assert not image[:,ask["pen"]].any()
    assert torch.equal(text[:b], text[b:]) and not torch.equal(image[:b,:3], image[b:,:3])
    packet = Packet(book.tails[text], book.words[text], image)
    truth = {}
    spelling = cards.world.spelling[letters[names]].repeat(2,1,1)
    heights = shapes.repeat(2,1,1)
    for task, slots in ask.items():
        j = torch.from_numpy(np.stack(targets[task], 1))
        if task=="reverse":
            truth[task] = spelling[row[:,None], j]
        elif task=="pen":
            truth[task] = heights[row[:,None], j]
        else:
            truth[task] = mapping[:, slots].gather(2, j[...,None]).squeeze(-1)
    hypothetical = mapping[:, ask["after"]].gather(2, torch.from_numpy(
        np.stack(targets["possible"], 1))[...,None]).squeeze(-1)
    assert (hypothetical!=truth["after"]).all()
    sig = fingerprint((*packet, *truth.values(), hypothetical))
    return Record(packet, ask, truth, sig, depth, hypothetical)


def predict(net, pack, mode):
    if mode == "A":
        tail, _, rgb = pack
        return net.body(Panels(tail.long(), rgb, tail.new_ones(tail.shape[:2])))[0], 0
    if mode == "X":
        intro = Packet(*(v[:, :3] for v in pack))
        _, before = net(intro)
        replacement = before.body._replace(links=before.body.links.roll(len(pack.tail)//2,0))
        suffix = Packet(*(v[:, 3:] for v in pack))
        return net(suffix, State(replacement, before.preview))[0], 3
    cap = {"B":1., "P":.5, "Z":0.}[mode]
    return net(pack, limit=cap)[0], 0


def score(net, dataset, mode, dev, width):
    batch, ask, truth, stamp, depth, hypothetical = dataset
    n = len(batch.tail)//2
    values = {}
    for j in range(0,n,width):
        idx = torch.arange(j,min(j+width,n))
        selected = torch.cat((idx, idx+n))
        part = Packet(*(t.index_select(0,selected).to(dev) for t in batch))
        pred, offset = predict(net, part, mode)
        for task, times in ask.items():
            output = getattr(pred, task if task in ("pen","reverse") else "point")
            answer = output[:, [x-offset for x in times]].argmax(-1).cpu()
            if task not in values:
                values[task] = torch.empty_like(truth[task])
            values[task][selected] = answer
    base = {}
    for task in truth:
        hit = values[task]==truth[task]
        base[task] = hit.all(-1) if hit.ndim==3 else hit
    before = base["real"] & base["after"]
    base["joint"] = before & base["possible"]
    # Recompute the proposed destination in the final physical layout.
    # The other two roles have distinct true positions. For the precise
    # intrusion test we need the destination from the provisional world.
    base["intrusion"] = values["after"]==hypothetical
    others = truth["point"].roll(n,0)
    distinct = others!=truth["point"]
    base["donor"] = (values["point"]==others)[distinct].reshape(2*n,2)
    base["complete"] = torch.cat([base[k] for k in truth], 1).all(1, keepdim=True)
    for key in ("joint", "complete"):
        base[key+"_twins"] = base[key][:n] & base[key][n:]
    bits = {k:"".join(str(int(x)) for x in v.flatten().tolist()) for k,v in base.items()}
    return dict(mode=mode, bits=bits, counts={k:[s.count("1"),len(s)] for k,s in bits.items()})


@torch.inference_mode()
def run(tags, dev, width=16, code="R3B", factory=create, salts=SALTS):
    units = {tag:factory(tag,dev) for tag in tags}
    docs = {tag:dict(tag=tag, checksum=checksum(net.control), width=width, worlds=WORLDS, panels=[])
            for tag,net in units.items()}
    for fresh in (False, True):
        book = Book(True, fresh, "cpu")
        for salt in salts:
            for depth in (2,8,32):
                data = testset(book, salt, depth, fresh)
                for name, net in units.items():
                    record = dict(fresh=fresh, salt=salt, depth=depth, test=data.proof, outcomes={})
                    modes = ("B", "A", "P", "Z", "X") if depth==32 else ("B",)
                    for mode in modes:
                        record["outcomes"][mode] = score(net, data, mode, dev, width)
                    docs[name]["panels"].append(record)
                    save(OUT/code/f"{name}_test.json", docs[name])
                print("finished", fresh, salt, depth, flush=True)
                del data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--jobs", nargs="+", required=True)
    cli.add_argument("--width", type=int, default=16)
    opt = cli.parse_args()
    settings()
    run(opt.jobs, opt.device, opt.width)
