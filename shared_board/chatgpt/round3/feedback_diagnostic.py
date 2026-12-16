"""R3FD. Privileged role control inside the examiner. Never used by an app."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feedback_test import instructions, panel, signature
from feedback_current import FreeStream, Scoped, restore
from word_eval import check_pair, weights
from word_competition import load_competition
from long_visit import Player, save, visit
from route_train import encode, best_match, ROLES
from route_eval import Lines

SALTS = (264221, 612343)


def role(question):
    # This privilege stays inside the observer. All generated named lines
    # here refer to exactly one family member, animal or other person.
    tokens = re.findall(r"[a-z]+", question.lower())
    found = [i for i, r in enumerate(ROLES) if r in tokens]
    assert len(found) <= 1 and (found or question == "Thank you.")
    return found[0] if found else 6


def assignment(router, dev):
    probes = [s for r in ROLES for s in (f"What is my {r}'s name?", f"What is my {r} called?")]
    probes.extend(["Hello.", "Thank you."])
    scores = router(encode(probes, dev)).reshape(7,2,7).mean(1)
    # The R3R matching code always visits eight columns. R3UR emits
    # just seven. The unreachable column cannot win a finite assignment.
    return best_match(torch.nn.functional.pad(scores, (0,1), value=-float("inf")))


class Known(Lines):
    def __init__(self, sample, mapped):
        super().__init__(sample)
        self.prescribed = [[mapped[role(q)] for q in row] for row in self.lines]

    def __call__(self, player, position, replies, step):
        pulsed = [len(row) for row in self.codes]
        super().__call__(player, position, replies, step)
        for i, prior in enumerate(pulsed):
            if len(self.codes[i]) > prior:
                player.state[9][i] = self.prescribed[i][prior]


def audit(rows, codes, target):
    scores = {}
    for story, choices, expected in zip(rows, codes, target, strict=True):
        for (_, _, task, _), choice, desired in zip(story, choices, expected, strict=True):
            hits, total = scores.get(task, [0,0])
            scores[task] = [hits+int(choice==desired), total+1]
    return scores


@torch.inference_mode()
def test(seed, dev):
    check_pair(seed, "R3F")
    tasks = dict(instructions=instructions(SALTS[0]), extra=panel(SALTS[1]))
    refs = weights(seed)
    record = dict(seed=seed, salts=SALTS, panels={name:signature(t) for name,t in tasks.items()}, routes={})
    dst = f"results/R3FD/{seed}.json"
    for arm in "CG":
        router = load_competition(seed, arm, dev)
        manual = assignment(router, dev)
        record["routes"][arm] = dict(match=manual)
        tune = restore(seed, arm, dev)
        for k, unit in (("X",Scoped(refs, dev, router)), ("F",FreeStream(refs, dev, router, tune))):
            runner = Player(unit, 64)
            for test_name, sample in tasks.items():
                role_control = Known(sample, manual)
                ordinary = Lines(sample)
                main = visit(runner, sample, hook=ordinary)
                forced = visit(runner, sample, hook=role_control)
                assert role_control.codes == ordinary.codes
                addr = audit(sample, ordinary.codes, role_control.prescribed)
                result = record["routes"][arm].setdefault(test_name, addr)
                assert result == addr
                for end, view in [("",main), ("IC",forced)]:
                    record.setdefault(arm+k+end,{})[test_name] = view
                save(dst, record)
                print(seed, arm+k, test_name, flush=True)


def report():
    folder = HERE/"results"/"R3FD"
    items = []
    for i in (1,2,3):
        d = json.loads((folder/f"{i}.json").read_text())
        for f in "CG":
            for choice in ("X","F"):
                for hint in ("","IC"):
                    arm = f+choice+hint
                    record = dict(model=arm, seed=i)
                    for study, fields in (("instructions","first missing intro edit recall"),("extra","novel refuse recheck")):
                        data = d[arm][study]
                        for field in fields.split():
                            z = data["percent"][field]
                            yes,total = d["routes"][f][study][field]
                            assert total == data["counts"][field][1]
                            record[field] = z
                            record["gain_"+field] = round(z - d[f+choice][study]["percent"][field], 3)
                            record["address_"+field] = round(100*yes/total, 3)
                    items.append(record)
    with (folder/"per_panel.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, lineterminator="\n", fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)
    print("checked",len(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, nargs="+", default=[1,2,3])
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", action="store_true")
    opt = p.parse_args()
    torch.set_num_threads(1)
    if opt.report:
        report()
    else:
        for i in opt.seed:
            test(i,opt.device)
