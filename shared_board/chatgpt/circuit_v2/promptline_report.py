"""PROMPTLINE. Require both traversals and publish numeric choices and digests only."""
from pathlib import Path
from itertools import zip_longest
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import promptline_run as run
import promptline_counts as public
from promptline_run import history, r, lab, ARMS, COURSE, path, folder, pin, sha, setup
from pilothouse_report import utterance
from report import output


def replay(h, i, full=False):
    d = folder(h, i)
    first, second = run.PHASES[2:] if full else run.PHASES[:2]
    a, b = [lab.sealed(d / (p+".json")) for p in (first, second)]
    assert a == b and a["proof"]["cfg"] == lab.sealed(d / "check.json")["proof"]["cfg"]
    cfg = a["proof"]["cfg"]
    assert cfg["seed"] == i and cfg["code"] == run.code() and cfg["count"] == 7047
    assert cfg["fixed"] == 61440 and cfg["package"] == lab.proof(h, i)["sha"]
    ref = history.verified(h, i, COURSE)
    assert cfg["shots"] == ref["digest"] and cfg["writer"] == ref["proof"]["cfg"]["actor"]
    assert cfg["basis"] == ref["proof"]["cfg"]["basis"]
    assert a["proof"]["ids"] == (r.cases.optical() if full else list(range(24)))
    checked = {}
    times = [0, 0]
    for arm in ARMS:
        reader, rec = run.training.reader(h, i, arm)
        assert cfg[arm] == dict(source=pin(rec), values=run.fingerprint(reader.state_dict()))
        for n, j in enumerate(a["proof"]["ids"]):
            left, right = [lab.sealed(path(d, arm, j, p)) for p in (first, second)]
            assert left["digest"] == a["proof"]["items"][arm][n] == right["digest"]
            x = left["proof"]
            assert x == right["proof"] and x["arm"] == arm and x["index"] == j and x["cfg"] == pin(cfg)
            if full:
                assert x["data"]["snapshot"] == sha(d / f"{arm}_{j}.pt")
            checked[arm, j] = x["data"]
            times[0] += left["ms"]
            times[1] += right["ms"]
    info = dict(seed=i, writer=cfg["writer"], package=cfg["package"], head=cfg["count"],
                fixed=cfg["fixed"], basis=cfg["basis"], control=cfg["shots"], code=pin(cfg["code"]),
                together=cfg["together"]["values"], equal=cfg["equal"]["values"],
                first_ms=times[0], reverse_ms=times[1], record=a["digest"])
    return info, checked, ref["proof"]


def differing(a, b):
    return next((j for j, (x, y) in enumerate(zip_longest(a, b)) if x != y), -1)


def release(i, arm, j, k, task, start, evidence, x, old):
    f, n = divmod(k, 4)
    assert x["before"] == start and x["query"] == pin(r.panel(i)[f][j][n])
    assert all(evidence[b] == old[b] for b in ("volts", "signals"))
    first = old["reply"]
    assert x["bank"] == first["bank"] and x["query"] == first["query"]
    words = set(re.findall("[a-z]+", x["reply"]["text"].lower()))
    bits = {k: int(v.lower() in words) for k, v in zip(("tool", "person", "place"), task["role"], strict=True)}
    return dict(seed=i, arm=arm, family=r.GROUPS[f], j=j, n=n, start=start,
                **utterance(x), **bits, volts=evidence["volts"], signals=evidence["signals"],
                first_raw=x["raw"][0], first=x["ids"][0], raw_trace=pin(x["raw"]),
                prior_raw=pin(first["raw"]), tape=pin(x["ids"]), prior_tape=pin(first["ids"]),
                attempt_change=differing(x["raw"], first["raw"]), text_change=differing(x["ids"], first["ids"]))


def export(h, i):
    header, checked, ref = replay(h, i)
    items = []
    for j, task in enumerate(r.cases.play("direct")):
        prior = history.branches(h, i, COURSE, j, ref)
        for arm in public.SYSTEMS:
            if arm != "joint":
                b = checked[arm, j]
                assert (b["account"], b["common"], b["source"]) == (j, prior["start"], pin(prior))
                assert len(b["replies"]) == 12
            for k, control in enumerate(prior["branches"]):
                rec = None if arm == "joint" else b["replies"][k]
                e, x = (control, control["reply"]) if rec is None else (rec["evidence"], rec["answer"])
                items.append(release(i, arm, j, k, task, prior["start"], e, x, control))
    return dict(**header, items=pin(items)), items


def report(h):
    table = dict(runs=[], items=[])
    for i in (1, 2, 3):
        if (h / "v2promptline29" / str(i) / "repeat.json").is_file():
            header, items = export(h, i)
            table["runs"].append(header)
            table["items"].extend(items)
    assert table["runs"]
    table.update(public.total(**table))
    for name, records in table.items():
        n = 288 if name == "items" else 1024
        for j in range(0, len(records), n):
            output(f"promptline_{name}_{1+j//n:03d}.csv", records[j:j+n])
        assert records == list(public.rows(name, "promptline")), name
    public.verify()


if __name__ == "__main__":
    setup()
    report(Path(sys.argv[1]))
