"""TALLYROOM. Context from four live answers, then four independent last branches."""
from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tallyroom_cases as c
import worksheet_run as w
from worksheet_run import torch, setup, verify, save, pin, sha, hear, fingerprint

PINS = (
    "312c909c73227dc63b7daf2478538eb4068ee0270b9eb3ab184f37a416726c13",
    "8bedf98edc443d33e9ca429ba9a7bec12506fc3132db6ba108b19e0200f4214c",
    "5f3fa1c00bf14ac5c02f52124cf37f90966b0333df5f39f5456769f7640f8c1f",
)


def room(h, i, arm):
    assert i in (1, 2, 3) and arm in w.ARMS
    d = h / "v2tallyroom30" / str(i) / arm
    assert d.resolve() == d and all(not (q/".git").exists() for q in d.parents)
    d.mkdir(parents=True, exist_ok=True)
    return d


def targets(row):
    use, j, first, texts, x, y = row
    return {f"{panel}_{direction}": line for panel, direction, line in c.probes(use, j)}


def location(d, row, stage):
    assert stage in ("exam", "repeat", "state")
    ending = "state.pt" if stage == "state" else stage + ".json"
    f = d / ("_".join(map(str, row[:3])) + "_" + ending)
    assert f.resolve() == f
    return f


def take(author, row, file, old=None):
    state = None
    earlier = []
    for text in row[3]:
        record, state = w.free(author, text, state, 32)
        earlier.append(record)
    stamp, restored = hear.lab.restore(file, state, old)
    view = targets(row)
    if old is not None:
        state = restored
        view = dict(reversed(list(view.items())))
    later = {}
    for key, message in view.items():
        later[key], _ = w.free(author, message, state, 32)
    assert fingerprint(state) == earlier[-1]["after"]
    return dict(saved=stamp, earlier=earlier, later=later)


def look(d, cfg, row, stage):
    rec = hear.lab.sealed(location(d, row, stage))
    proof = rec["proof"]
    assert proof["source"] == pin(cfg) and proof["case"] == pin(row)
    data = proof["data"]
    assert data["saved"] == sha(location(d, row, "state"))
    old = None
    for previous, query in zip(data["earlier"], row[3], strict=True):
        assert (previous["before"], previous["query"]) == (old, pin(query))
        old = previous["after"]
    assert data["later"].keys() == targets(row).keys()
    for name, query in targets(row).items():
        z = data["later"][name]
        assert z["query"] == pin(query) and z["before"] == old
    for z in [*data["earlier"], *data["later"].values()]:
        assert 0 < len(z["ids"]) == len(z["attempt"]) == len(z["solo"]) <= 32
        assert z["bad"] == sum(x != y for x, y in zip(z["attempt"], z["ids"], strict=True))
        assert z["ended"] == (3 in z["ids"]) == (z["ids"][-1] == 3)
    assert 0 < rec["seconds"] < 7200
    return rec


def budget(d, start, total):
    w.guard(d, start, total)
    assert sum(x.stat().st_size for x in d.iterdir()) <= 96*2**20


@torch.no_grad()
def run(h, i, a, stage):
    assert stage in ("exam", "repeat")
    start = time.monotonic()
    d = room(h, i, a)
    budget(d, start, 0)
    assert c.audit(i) == PINS[i-1]
    actor, base = w.fit.active(h, i, a)
    original = verify(w.room(h, i, a) / "model.json")
    assert all(original[k] == v for k, v in base.items())
    assert original["runner"] == sha(Path(w.__file__)) and original["engine"] == str(torch.__version__)
    cfg = dict(seed=i, arm=a, worksheet=pin(original), model=base["model"], deck=PINS[i-1],
               runner=sha(Path(__file__)), cases=sha(Path(c.__file__)))
    dest = d / "model.json"
    if not dest.exists():
        assert stage == "exam"
        save(dest, dict(digest=pin(cfg), proof=cfg, seconds=time.monotonic()-start))
    assert verify(dest) == cfg
    reverse = stage == "repeat"
    total = 0.
    results = {}
    with w.t.sim.model.routed(actor.author.net, "slow"), hear.cell.linked(actor, "coupled"):
        for n, row in enumerate(c.deck(i)[::(-1 if reverse else 1)], 1):
            budget(d, start, total)
            dest = location(d, row, stage)
            previous = look(d, cfg, row, "exam")["proof"] if reverse else None
            if not dest.exists():
                tic = time.monotonic()
                prior = previous["data"]["saved"] if reverse else None
                data = take(actor.author, row, location(d, row, "state"), prior)
                proof = dict(source=pin(cfg), case=pin(row), data=data)
                if reverse:
                    assert proof == previous
                save(dest, dict(proof=proof, digest=pin(proof), seconds=time.monotonic()-tic))
            rec = look(d, cfg, row, stage)
            if reverse:
                assert rec["proof"] == previous
            results[pin(row)] = rec["digest"]
            total += rec["seconds"]
            if n == 1 or n % 6 == 0:
                print("TALLYROOM", i, a, stage, n, round(total, 2), flush=True)
    assert w.identity(actor) == cfg["model"] and len(results) == 48
    dest = d / (stage + ".json")
    if not dest.exists():
        save(dest, dict(digest=pin(results), proof=results, seconds=total))
    assert verify(dest) == results
    if reverse:
        assert verify(d/"exam.json") == results
    budget(d, start, total)
    print("TALLYROOM", i, a, stage, "verified", pin(results), flush=True)


if __name__ == "__main__":
    setup()
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
