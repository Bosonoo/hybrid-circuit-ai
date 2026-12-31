"""Derive redacted SPURTRACK decisions. The compiler reads no owner material."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milepost_scores as old
from milepost_scores import ms, first, h, w, o
import spurtrack as s
import spurtrack_count as test


def include(i, a, d, out, table):
    tag = dict(seed=i, arm=a)
    q = w.read(d/"trips_exam.json")["proof"]
    assert q == w.read(d/"trips_repeat.json")["proof"]
    trip = table["trips"][-1]
    trip["origin_slots"] = trip.pop("changed_words")
    fit = w.read(d/"fit.json")["spec"]["course"]
    for k in ("explicit", "reference", "selection", "cuts"):
        trip[k] = fit[k]
    trip["redirects"] = fit["redirected"]*int(a == "vary")
    assert fit["prior"] == {k: v[i-1] for k, v in s.base.PINS.items()}
    branch = []
    letters = q["alphabet"]
    for j, row in enumerate(q["records"]["original"]):
        raw = row["extra"]
        actual = dict(row["replies"], redirect=raw["redirect"])
        codes = {}
        for k in test.NAMES:
            free = raw["raw_"+k]
            assert free[:2] == free[2:4] == actual[k][:2]
            for prefix, data in (("actual", actual[k]), ("raw", free)):
                assert all(x in (0, 1) for x in data[1::2])
                assert all(0 <= x < 4096 for x in data[::2])
                codes[prefix+"_"+k] = o.parse(data, letters)
        branch.append(dict(**tag, j=j, record=w.stamp(row), state=row["saved"], **codes))
    assert len(branch) == 270
    table["branches"].extend(branch)
    logs = w.read(d/"ordinary1024_answers.json")
    check = w.read(d/"ordinary1024_exam.json")["proof"]
    assert w.stamp(logs) == check["history"]
    for slot in sorted(logs, key=int):
        for p in logs[slot]["rows"]:
            quiet = "".join(str(int(m["quiet"])) for m in p["marks"])
            right = "".join(str(int(m["exact"])) for m in p["marks"])
            assert sum(int(hh == "1" and rr == "0") for hh, rr in zip(quiet, right, strict=True)) == p["unwanted"]
            card = w.stamp([p["kind"], p["i"], p["twin"]])
            table["ordinary"].append(dict(**tag, card=card, quiet=quiet, exact=right))
    index = s.ORDER.index((i, a))
    cost = w.read(s.root(out)/f"cost{index}.json")
    assert cost["seed"] == i and cost["arm"] == a
    row = dict(**tag, order=index, outcomes=test.r.stamp([[str(z) for z in x.values()] for x in branch]))
    row.update({k: cost[k] for k in ("used", "other", "running", "size")})
    row.update({k: cost["times"][k] for k in s.PHASES})
    table["cost"].append(row)


def emit(src, out, write):
    old.split(src, out)
    s.reserve(out)
    assert all((s.dest(out, i, a)/"trips_repeat.json").is_file() for i, a in s.ORDER)
    old.study = s
    ms.sources = first.sources = source = s.Input("agree")
    s.install(source)
    first.check_model = ms.check_model
    tab = defaultdict(list)
    for i in test.SEEDS:
        orig = h.historic(src, i)
        h.at(tab, i, "baseline", orig["whole"], orig, orig["stories"], orig["old"], orig["ordinary"],
             orig["items"], orig["proofs"], False)
        for a in s.ARMS:
            d = s.dest(out, i, a)
            source.lesson = a
            scratch = defaultdict(list)
            first.grade(src, out, i, "after", scratch, orig)
            for key, rows in scratch.items():
                for row in rows:
                    assert row["arm"] == "after"
                    tab[key].append(dict(row, arm=a))
            previous = ms.m.destination
            try:
                ms.m.destination = s.dest
                ms.more(src, out, i, a, tab)
            finally:
                ms.m.destination = previous
            old.parse(src, out, i, a, d, tab)
            include(i, a, d, out, tab)
    for row in tab["writers"]:
        row.pop("integrated")
    assert len(tab["branches"]) == 6*270 and len(tab["ordinary"]) == 6*192
    for k, values in tab.items():
        chunks = {"visits": 288, "fresh": 234, "onward": 270, "branches": 270}
        test.table(k, values, chunks.get(k, 512), write)
    print("SPURTRACK verified", len(tab["branches"]), "augmented reference histories")


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[3:] in ([], ["--write"])
    emit(Path(sys.argv[1]), Path(sys.argv[2]), len(sys.argv) == 4)
