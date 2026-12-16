"""R3A. More independent rows, or load balance on the existing terminals?"""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adjacent import Adjacent, ARMS, H
from gesture_model import ROW
from gesture_world import pools, ABC, VOCAB, fingerprint
from gesture_story import PANEL, create, chunk
from gesture_train import hardware, checksum, save, OUT
from gesture_digest import ci, bootstrap
from gesture_load import restore, part, joined, unpack, checks

PANELS = (192729, 381547)
CASES = (("two", 2), ("six", 6), ("twelve", 12))
MODES = {"B": 64, "H": 64, "D": 64, "H2": 128, "H4": 256, "H16": 1024}


def balance(scores):
    """log space column inhibition on the unlabelled practice distribution.

    Scores are [heads, examples, rails]. Preserve all data rows, so each
    different syllable contributes six practice examples. Fit one offset
    for each shared terminal. No desired addresses or test words.
    """
    z = scores.to(device="cpu", dtype=torch.float64)
    bias = torch.zeros_like(z[:, :1])
    for scale in (1., 4., 16., 64., 256., 1024., 4096.):
        for _ in range(180):
            logp = ((z + bias) * scale).log_softmax(-1)
            error = logp.logsumexp(1, keepdim=True)
            bias -= (error - error.mean(-1, keepdim=True)) / scale
    return bias[:, 0].to(scores)


def letters(net, held):
    words = [VOCAB[i] for i in pools("cpu", held)[1]]
    ids = torch.tensor([[ABC.index(c) for c in w] for w in words], device=net.abc.device)
    return net.abc[ids].flatten(1)


class Expanded(Adjacent):
    def configure(self, condition):
        self.condition = condition
        self.rows = MODES[condition]
        self.divisions = self.rows // ROW
        self.partition = torch.randperm(ROW, generator=torch.Generator().manual_seed(143281)).to(self.abc.device)
        self.calibration = []
        if condition == "D":
            sample = letters(self, held=False)
            for layer, data in [(self.left, sample[:, :64]), (self.right, sample[:, 64:])]:
                score = layer(data).view(len(data), H, 8).transpose(0, 1)
                delta = balance(score)
                layer.bias.add_(delta.flatten())
                self.calibration.append(delta.tolist())

    def choose(self, key):
        winner = key.argmax(-1)
        if self.divisions == 1:
            return winner
        secondary = winner.roll(-1, -1)
        section = self.partition[secondary] % self.divisions
        return self.divisions * winner + section

    def signals(self, inputs):
        raw = super().signals(inputs)
        if self.condition == "B":
            return raw
        index = self.choose(raw.key)
        y = torch.zeros(*index.shape, self.rows, device=index.device, dtype=raw.key.dtype)
        one = y.scatter_(-1, index.unsqueeze(-1), 1.)
        return raw._replace(key=one)

    def initial(self, b):
        base = super().initial(b)
        if self.rows == ROW:
            return base
        return base._replace(links=base.links.new_zeros(b, H, self.rows, 24),
                             key=base.key.new_zeros(b, H, self.rows))

    def audit(self):
        test = letters(self, held=True)
        drive = self.log_gain.clamp(-1, 4).exp()
        left = (self.left(test[:, :64]).view(-1, H, 8)*drive).softmax(-1)
        right = (self.right(test[:, 64:]).view(-1, H, 8)*drive).softmax(-1)
        k = self.choose((left.unsqueeze(-1)*right.unsqueeze(-2)).flatten(-2))
        unique = [len(x.unique()) for x in k.T]
        pairs = [(x[:, None].eq(x[None])).triu(1).sum().item() for x in k.T]
        init = self.initial(1)
        return dict(unique=unique, pair_collisions=pairs, winners=k.T.tolist(),
                    links=init.links.numel(), pending=sum(x.numel() for x in init[1:]),
                    calibration=self.calibration, hash=checksum(self))


def model(tag, device, mode):
    net = restore(tag, device, Expanded, "R3NRT")
    net.configure(mode)
    return net


@torch.inference_mode()
def run(device, jobs, width=None):
    hardware(device)
    for mode in jobs:
        step = width or {"H4": 12, "H16": 4}.get(mode, 32)
        # Every input and target is built on CPU so the test panels do not
        # depend on which device evaluates an arm or the width of its chunks.
        nets = {k+s: model(k+s, device, mode) for k in ARMS for s in "123"}
        doc = dict(mode=mode, rows=MODES[mode], width=step, models={k:v.audit() for k,v in nets.items()}, panels=[])
        for salt in PANELS:
            for kind, n in CASES:
                case = create("cpu", salt, n, kind)
                inputs, at, goal, old, cut = case
                sig = fingerprint((*inputs, *at.values(), *goal.values(), old))
                parts = {k: [] for k in nets}
                move = lambda d: {k: v.to(device) for k, v in d.items()}
                for start in range(0, PANEL, step):
                    x, q, a, p, marker = chunk(case, start, min(step, PANEL-start))
                    group = type(x)(*(v.to(device) for v in x)), move(q), move(a), p.to(device), marker
                    for tag, net in nets.items():
                        parts[tag].append(part(net, group))
                row = dict(salt=salt, kind=kind, identity=sig, raw={t:joined(v) for t,v in parts.items()})
                doc["panels"].append(row)
                save(OUT / "R3A" / (mode+".json"), doc)
                print("saved", mode, salt, kind, flush=True)


def report():
    p = OUT / "R3A"
    docs = {m: json.loads((p/f"{m}.json").read_text(encoding="utf-8")) for m in MODES}
    summary, contrasts, control = [], [], {}
    confidence = {}
    for m, d in docs.items():
        assert len(d["panels"]) == 6
        for salt in PANELS:
            w = bootstrap(PANEL, salt)
            group = {}
            for row in d["panels"]:
                kind = row["kind"]
                if row["salt"] != salt:
                    continue
                for tag, bits in row["raw"].items():
                    data = unpack(bits)
                    key = (tag, salt, kind)
                    old, sig = control.setdefault(key, (data, row["identity"]))
                    assert sig == row["identity"]
                    stats = {k: round(100*float(v.mean()), 5) for k, v in data.items()}
                    fields = ["point", "reverse", "pen", "both"]
                    diff = {k: ci(data[k].astype(float)-old[k].astype(float), w) for k in fields}
                    group[tag, kind] = stats, {k: 100*float(data[k].mean()-old[k].mean()) for k in fields}
                    confidence[f"{m}_{tag}_{salt}_{kind}"] = dict(
                        rates={k: ci(data[k], w) for k in fields}, deltas=diff)
                    summary.append(dict(mode=m, model=tag, panel=salt, case=kind,
                                        passed=int(all(checks(stats).values())), **stats))
            for tag in d["models"]:
                floor = all(all(checks(group[tag, kind][0]).values()) for kind, n in CASES)
                retain = min(group[tag, k][1][y] for k in ("two", "six") for y in ("point", "reverse", "pen"))
                benefit = group[tag, "twelve"][1]
                gain = max(benefit["reverse"], benefit["pen"])
                ok = floor and retain >= -2 and gain >= 10 and benefit["both"] >= 10
                counts = d["models"][tag]
                contrasts.append(dict(mode=m, model=tag, panel=salt, passed=int(ok), floors=int(floor),
                                      retain=round(retain, 4), gain=round(gain, 4), both=round(benefit["both"], 4),
                                      collisions=sum(counts["pair_collisions"]), links=counts["links"],
                                      pending=counts["pending"]))
    import csv
    for records, title in ((summary, "per_panel"), (contrasts, "decision")):
        with (p/f"{title}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    save(p/"confidence.json", confidence)
    print("rows", len(summary))


@torch.inference_mode()
def smoke(device):
    hardware(device)
    x = create(device, 157963, 4, "before", 3, False, 2)[0]
    record = {}
    for tag in ["CPE1", "GPE1"]:
        net = restore(tag, device, Adjacent, "R3NRT")
        for mode in MODES:
            m = model(tag, device, mode)
            first, st = m(x)
            assert st.links[0].numel() == MODES[mode]*H*24
            assert st.links.abs().max() <= 1.00001
            if mode == "B":
                assert all(torch.equal(y, z) for y, z in zip(first, net(x)[0]))
            if mode != "B":
                assert (m.signals(x).key.sum(-1)==1).all()
            # No held word counts or accuracy in this check.
            record[tag+mode] = [st.links[0].numel(), sum(z[0].numel() for z in st[1:])]
    print("checked", len(record), "cases")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("action", choices=["smoke", "test", "report"])
    cmd.add_argument("--device", default="cuda")
    cmd.add_argument("--mode", choices=MODES, nargs="+", default=list(MODES))
    cmd.add_argument("--width", type=int)
    args = cmd.parse_args()
    if args.action == "test":
        run(args.device, args.mode, args.width)
    elif args.action == "smoke":
        smoke(args.device)
    else:
        report()
