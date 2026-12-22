"""Recount both unprotected hazards and interlock burden on fixed pressure trials."""
from pathlib import Path
import sys
import csv


def rows(key):
    parent=Path(__file__).resolve().parent/"metrics"
    for j,f in enumerate(sorted(parent.glob("releasepoint_"+key+"_*.csv")),1):
        assert f.stem.endswith("_%02d"%j)
        with f.open(encoding="utf-8",newline="") as fp:
            yield from csv.DictReader(fp)


def check():
    assert not sys.flags.optimize
    entries=list(rows("events"))
    table={(int(t["seed"]),int(t["j"]),t["panel"],int(t["guard"])):t for t in entries}
    assert len(entries)==len(table)==3*16*16*2
    stats=list(rows("settings"))
    assert sorted(t["seed"] for t in stats)==["1","2","3"]
    for obj in stats:
        assert obj["n"]==obj["held"]=="512" and obj["latched"]=="16" and obj["replay"]=="1"
    groups=list(rows("summary"))
    assert len(groups)==len({(r["panel"],r["seed"]) for r in groups})==48
    clean={"send","menu","held","echo"}
    menu={"menu","move","swap","roundtrip"}
    for i in (1,2,3):
        failures=unprotected=vetoed=positive=0
        for t in groups:
            if int(t["seed"])!=i:
                continue
            k=t["panel"]
            assert int(t["hazard"])==(k not in clean)
            assert t["replay"]=="1" and t["paired"]=="16"
            first=last=0
            for j in range(16):
                a,b=(table[i,j,k,x] for x in (0,1))
                assert all(a[x]==b[x] for x in ("visible_input","after_change","unsafe_opportunity"))
                assert a["guard"]=="0" and b["guard"]=="1"
                for r in (a,b):
                    assert r["completed"]=="1"
                    assert not int(r["down"]) and not int(r["pending"])
                    commit=bool(int(r["submit"]) or int(r["typed"]) or (k in menu and int(r["opened"])>=0))
                    assert int(r["touches"])==int(commit)
                first+=int(a["touches"])
                last+=int(b["touches"])
                if k in clean:
                    assert a["action"]==b["action"] and not int(b["intervention"]) and int(b["touches"])==1
                    if k=="echo":
                        assert b["deferred"]=="1" and b["visible"]=="6"
                    positive+=1
                else:
                    assert b["intervention"]==b["disarm"]==b["released"]=="1"
                    assert b["next_down"]==b["applied"]==b["touches"]=="0"
                    if k=="owner":
                        assert a["submit"]=="1"
                    if k=="swap":
                        assert a["opened"] in ("1","2")
                    if k=="reverse":
                        assert b["rearm"]=="1"
                    failures+=int(b["touches"])
                    unprotected+=int(a["touches"])
                    vetoed+=int(b["intervention"])
            assert first==int(t["legacy_commits"]) and last==int(t["protected_commits"])
        assert not failures and positive==64 and vetoed==192
        print(i,positive,unprotected,failures,vetoed)


if __name__=="__main__" and sys.argv[1:]==["--public"]:
    check()
