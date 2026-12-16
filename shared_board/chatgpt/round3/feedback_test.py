"""R3F. Free continuations, pinned retention panels and unseen instructions."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feedback_current import CFB, FreeStream, Scoped, restore
from feedback_data import PEOPLE, TRAIN, INTRO, CHANGE, ROLES
from long_visit import Player, save, visit, weights
from question_test import measure, criteria, panel, NEW, OLD
from route_eval import Lines
from transfer import signature
from word_competition import load_competition
from word_eval import settings, check_pair

SALTS = (453041, 961321, 714361, 127599, 642457)
FIRST = (
    "We call my {} {}.", "My {} answers to {}.",
    "The name I picked for my {} is {}.", "By the way, my {} is called {}.",
    "Do remember my {} is named {}.", "My {} has a name, {}.",
    "I'd like you to meet my {}, {}.", "Everyone knows my {} as {}.",
)
EDIT = (
    "That was wrong, my {} is called {}.", "Wait, my {}'s name is {}.",
    "I now call my {} {}.", "Sorry, the name of my {} is {}.",
    "My {} has a different name now, {}.", "Please change my {}'s name to {}.",
    "No, the correct name for my {} is {}.", "My {} goes by {} now.",
)
assert set(TRAIN).isdisjoint(NEW + OLD)
assert set(FIRST+EDIT).isdisjoint(INTRO+CHANGE)


def instructions(seed):
    r = random.Random(seed)
    stories = []
    for j in range(64):
        role, missing = r.sample(ROLES, 2)
        n, m = r.sample(PEOPLE[24:], 2)
        q, p, u = r.sample(NEW, 3)
        fact = f"{role}'s name is {n}."
        changed = f"{role}'s name is {m}."
        stories.append([
            (FIRST[j % 8].format(role, n), "Okay, your " + fact, "intro", 0),
            (q.format(role), "Your " + fact, "first", 1),
            (EDIT[j // 8].format(role, m), "Okay, your " + changed, "edit", 0),
            (u.format(missing), "I don't know.", "missing", 0),
            ("Thank you.", "You are welcome.", "social", 0),
            (p.format(role), "Your " + changed, "recall", 3),
        ])
    return stories


def verdict(data, a, x):
    scores = criteria(data, a, x)
    new = data["instructions"]["percent"]
    scores["fresh"] = {k: new[k]>=v for k, v in dict(first=80, edit=80, recall=80, missing=90).items()}
    compare = [("five", "name"), ("two", "ordinary"), ("mixed", "known")]
    scores["retention"] = {k: data[p]["percent"][k] >= x[p]["percent"][k]-3 for p, k in compare}
    scores["primary"] = scores["passed"] and all(scores["retention"].values()) and all(scores["fresh"].values())
    scores["gain"] = round(new["first"] - x["instructions"]["percent"]["first"], 3)
    return scores


@torch.inference_mode()
def evaluate(seed, dev, code="R3F", salts=SALTS, loader=restore, build=FreeStream):
    check_pair(seed, code)
    shared = weights(seed)
    three, meta = settings(salts[:3])
    extra = panel(salts[3])
    act = instructions(salts[4])
    record = dict(seed=seed, meta=meta, extra_seed=salts[3], extra_signature=signature(extra),
                  instruction_seed=salts[4], instruction_signature=signature(act))
    target = f"results/{code}/test_{seed}.json"

    def test(key, net):
        raw = key == "A"
        item = measure(net, three, extra, raw)
        item["instructions"] = visit(Player(net, len(act)), act, hook=None if raw else Lines(act))
        record[key] = item
        if not raw:
            item["grade"] = verdict(item, record["A"], record[key[0]+"X"])
        save(target, record)
        print("saved", code, seed, key, flush=True)

    test("A", CFB(shared, dev))
    for family in "CG":
        encoder = load_competition(seed, family, dev)
        test(family + "X", Scoped(shared, dev, encoder))
        test(family + "F", build(shared, dev, encoder, loader(seed, family, dev)))


def report(code="R3F"):
    rows = []
    root = HERE / "results" / code
    for i in (1, 2, 3):
        check_pair(i, code)
        table = json.loads((root / f"test_{i}.json").read_text())
        assert i == table["seed"]
        for arm in ("A", "CX", "CF", "GX", "GF"):
            d = table[arm]
            a, b, q, r, n = [d[k]["percent"] for k in ("five", "mixed", "two", "extra", "instructions")]
            grade = d.get("grade")
            if grade is not None:
                assert grade == verdict(d, table["A"], table[arm[0]+"X"])
            row = dict(model=arm, seed=i, first=n["first"], edit=n["edit"], recall=n["recall"],
                       missing=n["missing"], intro=n["intro"], new_all=n["all"], names=a["name"],
                       late=a["late"], draw=a["draw"], lamp=a["lamp"], count=a["count"], cup=a["cup"],
                       unknown=a["unknown"], mixed=b["known"], mixed_unknown=b["unknown"],
                       mixed_memory=b["memory"], ordinary=q["ordinary"], reworded=q["new_words"],
                       blank=q["blank"], stale=d["two"]["stale"], independent=r["novel"],
                       refusal=r["refuse"], correction=r["recheck"])
            for p in ("five", "mixed", "two", "extra", "instructions"):
                flat = "".join(d[p]["outcomes"])
                assert len(d[p]["outcomes"]) == 64
                assert [flat.count("1"), len(flat)] == d[p]["counts"]["all"]
            row.update(gain=grade["gain"] if grade else "", r3u=int(grade["passed"]) if grade else "",
                       r3l=int(grade["ok"]) if grade else "", primary=int(grade["primary"]) if grade else "")
            rows.append(row)
    with (root / "per_panel.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("checked", code, len(rows))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=["test", "report"])
    arg.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
    arg.add_argument("--device", default="cuda")
    opt = arg.parse_args()
    torch.set_num_threads(1)
    if opt.action == "report":
        report()
    else:
        for k in opt.seed:
            evaluate(k, opt.device)
