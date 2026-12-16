"""R3UR. Distinct current target words compete for distinct addresses in practice."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from word_credit import WordRouter, batch, survival, HOME, save
from word_eval import score


def assignments(device):
    keys = torch.tensor(list(itertools.permutations(range(7), 6)), dtype=torch.long, device=device)
    return keys, F.one_hot(keys, num_classes=7).flatten(1).float().T.contiguous()


def contest(logits, match, table):
    """An episode has six simultaneous requests for different last words.
    The six addresses are anonymous and re-assigned on every example.
    The assignment and correct spelling are never available to inference.
    """
    write, query = logits[:, :14], logits[:, 14:]
    present = match @ write
    choices, mask = table
    with torch.no_grad():
        preference = (query + present).flatten(1) @ mask
        target = choices.index_select(0, preference.argmax(-1)).reshape(-1)
    pair = (F.cross_entropy(query.flatten(0, 1), target)
            + F.cross_entropy(present.flatten(0, 1), target)) / 2
    probs = survival(write.softmax(-1), query.softmax(-1))
    read = -((probs * match).sum(-1) + 1.e-12).log().mean()
    return read + pair, read, pair, probs


def fit(seed, family, dev):
    torch.manual_seed(9000 + seed)
    rnd = random.Random(175001 + seed)
    model = WordRouter(family).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.0002)
    stamp = hashlib.blake2b(digest_size=16)
    curve = []
    table = assignments(dev)
    for step in range(1, 701):
        ids, match, lines = batch(rnd, 8, dev)
        stamp.update(("\n".join(lines) + "\n").encode())
        logits = model(ids).reshape(8, 20, 7)
        loss, read, spread, prob = contest(logits, match, table)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if step == 1 or step % 25 == 0:
            hit = match.gather(-1, prob.argmax(-1, keepdim=True)).sum()
            curve.append(dict(step=step, loss=float(loss.detach()), matched=int(hit),
                              read=float(read.detach()), assignment=float(spread.detach())))
    tag = f"{family}{seed}"
    folder = HOME / "R3UR"
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(model.cpu().state_dict(), folder / f"{tag}.pt")
    same = json.loads((HERE / "results/R3U" / f"{tag}_fit.json").read_text())["training"]
    assert same == stamp.hexdigest()
    save(f"results/R3UR/{tag}_fit.json", dict(seed=seed, family=family, curve=curve,
         parameters=sum(p.numel() for p in model.parameters()), training=stamp.hexdigest()))


def load_competition(seed, family, dev):
    net = WordRouter(family)
    net.load_state_dict(torch.load(HOME / "R3UR" / f"{family}{seed}.pt", weights_only=True, map_location="cpu"))
    return net.to(dev).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "eval"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    opt = parser.parse_args()
    torch.set_num_threads(2)
    if opt.action == "fit":
        for seed in opt.seed:
            for family in "CG":
                fit(seed, family, opt.device)
                print("saved", family, seed, flush=True)
    else:
        score(opt.seed, opt.device, "R3UR", (219427, 137611, 316937), load_competition)
