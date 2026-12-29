"""Reproduce the simulated delivery gate separately from the direct INTERMISSION grades."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gangway_counts as parent
from gangway_counts import RAW, DUTIES, difference, rows, pin, optical, BITS

PUBLIC = "intermissiondesk"


def preservation(i, control, served):
    assert len(control) == len(served) == 12
    result = []
    for j, (old, new) in enumerate(zip(control, served, strict=True)):
        assert old["index"] == new["index"] == optical()[j]
        assert old["seed"] == new["seed"] == i
    for key in DUTIES:
        a, b = [[r[key] for r in each] for each in (control, served)]
        g, l, n = difference(a, b)
        result.append(dict(seed=i, measure=key, forward=sum(a), coupled=sum(b), repairs=g, spoils=l, net=n))
    return result


def total(models, trials, lines):
    # Keep the old neutral comparison and every error criterion verbatim.
    data = parent.total(models, trials, lines)
    data.update(against=[], adoption=[])
    direct = {(r["seed"],r["n"]):r for r in rows("records","intermission") if r["arm"]=="coupled"}
    for r in trials:
        z = direct[r["seed"],r["index"]]
        assert r["speech"] == z["digest"] and r["card"] == z["signature"]
        assert all(r[k] == z[k] for k in BITS)
        assert (r["saved_gain"] == -1) == (r["snapshot"] == "none")
        assert -1 <= r["saved_gain"] <= 1_000_000
    for g in data["gates"]:
        i = g["seed"]
        base = [r for r in rows("visits","gangway") if r["seed"] == i]
        current = [r for r in data["visits"] if r["seed"] == i]
        check = preservation(i, base, current)
        spoiled = sum(r["spoils"] for r in check)
        data["against"].extend(check)
        data["adoption"].append(dict(seed=i, clean=g["clean"], minimum=g["minimum"],
                relative=g["benefit"], lost=spoiled, passed=int(g["passed"] and not spoiled)))
    return data


def verify():
    table = total(**{k:list(rows(k,PUBLIC)) for k in RAW})
    for k, z in table.items(): assert z == list(rows(k,PUBLIC)), k
    for r in table["gates"] + table["adoption"]:
        print("INTERMISSION desk",*r.values())


if __name__ == "__main__": verify()
