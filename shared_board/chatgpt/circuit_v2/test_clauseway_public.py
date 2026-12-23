"""Standalone audit with no trained network, private files or PyTorch required."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_samewindow_public import table,key
import clauseway_cases as spec


def main():
    assert not sys.flags.optimize
    groups=defaultdict(dict)
    sets={key(r):r for r in table("clauseway","sets")}
    sums={(key(r),r["arm"],r["block"]):r for r in table("clauseway","summary")}
    for z in table("clauseway","choices"):
        k=key(z)
        assert z["arm"] in spec.ARMS and z["j"] in (*spec.VISITS,16)
        assert z["replay"]==sets[k]["replay"] and spec.lock()==sets[k]["course"]
        assert (z["plan"]==z["wanted"])==z["route"]
        r=groups[k,z["j"],z["site"]]
        assert z["arm"] not in r
        r[z["arm"]]=z
        if z["present"]:
            assert 1<=z["count"]<=spec.LIMIT and 0<=float(z["first_stop"])<=1
            assert 0<=float(z["first_p"])<=1 and len(z["trace"])==64
            assert z["content"]!=1 or z["done"]
            if z["kind"]=="story":
                assert z["content"]==int(all(z[x]for x in ("name","item","role","done")) and z["words"]>=6)
            if z["arm"]=="current"and z["done"] and z["sent"]==1:
                assert z["equal"]==1
        else:assert z["arm"]in ("current","without") and z["content"]==-1
    for (k,j,m),r in groups.items():
        assert set(r)==set(spec.ARMS)
        if not m or j==16:
            assert r["base"]["trace"]==r["fresh"]["trace"]
        if not r["base"]["files"]:
            assert r["current"]["trace"]==r["without"]["trace"]
        assert len({z["case"]for z in r.values()})==1
    for (k,arm,block),summary in sums.items():
        rows=[g[arm]for (f,j,m),g in groups.items()if k==f and (j==16)==(block=="new")]
        active=[r for r in rows if r["kind"]not in ("wait","discussion")]
        stories=[r for r in active if r["kind"]=="story"]
        assert summary["n"]==len(rows) and len(active)==summary["active"]
        assert summary["correct"]==sum(z["content"]==1 for z in active)
        assert summary["route"]==sum(z["route"]for z in rows)
        assert summary["opening"]==sum(z["content"]==1 for z in stories)
        assert summary["complete"]==sum(z["turn"]==1 for z in rows)
        assert summary["exact"]==sum(z["equal"]==1 for z in rows if z["sent"]==1)
        if sets[k]["full"]and block=="new":assert len(rows)==len(spec.NEW)
    assert groups and all(sets[k]["packets"]==len({j for f,j,m in groups if f==k})for k in sets)
    print("recounted",len(sets),"parents and",len(groups),"paired requests")


if __name__=="__main__":
    main()
