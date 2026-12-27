"""Check grouping, exact counterfactual grading, authority and quiet errors without Torch."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_counts as g
import damask_cases as d


def test():
    assert not sys.flags.optimize
    d.verify()
    for seed in (1,2,3):
        for panel in d.PANELS:
            examples=d.exam(seed,panel)
            rows=[dict(seed=seed,arm="original",panel=panel,j=j,real=x[5],transfer=x[4],place=x[1][5],
                       tied=0,blocked=0,repeat=0,raw=255,exact=255,silent=g.QUIET)for j,x in enumerate(examples)]
            score=lambda:g.panels(rows)["summary"][0]
            r=score()
            assert r["pass_panel"] and r["complete"]==96 and r["both"]==48 and r["groups"]==12
            rows[1]["raw"]^=8
            assert score()["raw"]==1 and score()["unwanted"]==0 and not score()["pass_panel"]
            rows[1]["raw"]^=8
            rows[1]["exact"]^=32
            rows[1]["place"]=rows[0]["place"]
            r=score()
            assert r["both"]==47 and r["same"]==1 and r["groups"]==11 and r["complete"]==95
            for j in range(3,19,2):
                rows[j]["exact"]^=32
            assert score()["both"]==39 and not score()["pass_panel"]
            for u,v in zip(examples[::2],examples[1::2]):
                assert u[1][5]==u[1][2]and v[1][5]!=v[1][2]
                assert u[1][1]==v[1][1] and u[1][2]==v[1][2]
            if panel=="novel":
                for x in examples:assert x[0][0].split(".")[0].split()[0]in d.FRESH[0]
    print("DAMASK counterfactual pairs, directions, groups, raw and applied quiet checks OK")


if __name__=="__main__":
    test()
    if sys.argv[1:]!=["fixture"]:g.test()
