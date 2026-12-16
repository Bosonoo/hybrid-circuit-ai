"""R3U. Keep the name task separate from broader transfer."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compact import CFB, Compact, weights
from route_eval import Player, Lines, verdict
from transfer import signature, mixed, pair_panel, paired, marks
from long_visit import PEOPLE, make_panel, visit, save
from word_credit import load_word


class Scoped(Compact):
    """Current selected locally. Consecutive newline pulses also open all reset wires."""
    def __init__(self, data, dev, selector):
        super().__init__(data, dev, selector)
        self.contacts = torch.arange(8, device=dev)[None, :]

    def initial(self, batch):
        return (*super().initial(batch), torch.zeros(batch, dtype=torch.bool, device=self.dev))

    def step(self, x, state, extras=None):
        lg, carried, trace = super().step(x, state[:11])
        # The existing CFB reset already depends on the incoming newline.
        # The extra bit enables the other seven branches only after a newline.
        bank = carried[6].view(len(x), 8, 4, 1536)
        others = self.contacts.ne(state[9][:, None]) & state[11][:, None]
        fraction = trace[3][:, None, :] * others[:, :, None]
        bank.addcmul_(fraction[..., None], 0.5 - bank)
        return lg, (*carried, x.eq(0)), trace


def check_pair(s, code="R3U"):
    c, g = [json.loads((HERE / f"results/{code}/{f}{s}_fit.json").read_text()) for f in "CG"]
    assert c["training"] == g["training"]
    assert abs(c["parameters"] / g["parameters"] - 1) < .01


def run_panels(net, panels, baseline=False):
    five, broad, twin = panels
    player = Player(net, len(five))
    listener = lambda panel: None if baseline else Lines(panel)
    return dict(five=visit(player, five, hook=listener(five)), mixed=visit(player, broad, hook=listener(broad)),
                two=paired(player, twin, listener(twin)))


def judge(row, baseline):
    a = verdict(row["five"], baseline["five"])
    b = marks(row, baseline)
    extra = b.pop("new_words")
    return dict(five=a, transfer=b, reworded=extra, passed=all(a.values()) and all(b.values()))


def settings(seeds):
    a, b, c = seeds
    data = make_panel(a, people=PEOPLE[24:]), mixed(seed=b), pair_panel(c)
    return data, dict(seeds=seeds, signatures=[signature(p) for p in data])


@torch.inference_mode()
def score(seeds, dev, code="R3U", salts=(619783, 870301, 484237), load=load_word, build=Scoped):
    torch.set_num_threads(1)
    panels, meta = settings(salts)
    for s in seeds:
        check_pair(s, code)
        state = weights(s)
        out = dict(seed=s, meta=meta)
        for f in "ACG":
            model = CFB(state, dev) if f == "A" else build(state, dev, load(s, f, dev))
            out[f] = run_panels(model, panels, baseline=f == "A")
            out[f]["grades"] = judge(out[f], out["A"])
            save(f"results/{code}/test_{s}.json", out)
            print("saved", code, s, f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    a = p.parse_args()
    score(a.seed, a.device)
