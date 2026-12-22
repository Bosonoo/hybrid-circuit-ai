"""Boundaries, paired comparisons, harmful checks and public replay."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recallwatch as rw


def examples():
    rows = []
    for j in range(6):
        for draw in (0,1):
            intact = int(draw == 1)
            checked = int(not intact and j<3)
            rows.append(dict(panel="single", j=j, draw=draw, name32=1,
                 name256=intact, name1024=1, name4096=intact, eligible=1,
                 direct=intact, chosen_look=checked, chosen=max(checked,intact),
                 chosen_strict=checked, blank=0, follow=1, distinct=1,
                 asks=checked, ordinary=max(checked,intact), seen=checked,
                 denied=intact, strict=checked, empty=0, followed=1))
    return rows


def test():
    cases = examples()
    row = rw.change(cases,"name")
    assert row["lost"]==6 and row["first_loss256"]==6 and row["first_loss4096"]==0
    chosen = rw.decisions(cases,"chosen","name4096")
    assert chosen["direction"]==1 and chosen["toward"]==3 and chosen["delta_points"]==50
    assert rw.decisions(cases[:-1],"chosen","name4096")["direction"]==-1
    assert rw.decisions(cases,"hand","denied")["direction"]==1
    cases[0]["denied"]=1
    cases[0]["strict"]=0
    # Same late port failure, but the alternative motor answer succeeds unassisted.
    assert rw.decisions(cases,"hand","denied")["miss"]==5
    assert rw.decisions(cases,"hand","name4096")["miss_gain"]==2
    assert rw.decisions(cases,"hand","name4096")["direction"]==0
    for r in cases[1:4:2]:
        r["chosen"]=0
        r["chosen_look"]=1
    assert rw.decisions(cases,"chosen","name4096")["hurt"]==2
    assert rw.decisions(cases,"chosen","name4096")["direction"]==0
    for r in cases:
        r["name4096"]=1
    assert rw.change(cases,"name")["recovered_between"]==6
    assert rw.decisions(cases,"chosen","name4096")["delta_points"]==""
    try:
        rw.same({"a":"x"},{"a":"y"},"a")
    except ValueError:
        pass
    else:
        raise AssertionError("receipt mismatch accepted")


def test_public():
    t = rw.audit(rw.HERE/"metrics")
    assert len(t["inventory"])==18
    identity = lambda s: tuple(s[k] for k in rw.FIT)
    for a in t["inventory"]:
        group = [v for v in t["matched"] if identity(v)==identity(a)]
        assert len(group)==48*a["end_ready"]
        if a["port_ready"]:
            assert all(v["direct"]==v["name4096"] for v in group)
            for v in group:
                for m in ("chosen","probability"):
                    expected = v["own"] if v[m+"_look"] else v["direct"]
                    assert v[m]==expected
    print("Matched trajectories and controls verified")


if __name__=="__main__":
    test()
    if "--public" in sys.argv:
        test_public()
    print("RECALLWATCH checks passed")
