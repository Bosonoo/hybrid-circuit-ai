"""Check INKPAIR scoring with a deliberately non-diverging duplicate.
No policy calls. No donor can carry a different name in this fixture.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkpair_scores as grade
from inkpair_scores import u,ip


def check():
    unedited={u.head(r):r for r in u.official("items") if r["mode"]=="taught"}
    table=dict(runs=[],drafts=[],answers=[])
    for source in u.official("runs"):
        i=source["seed"]
        table["runs"].append(dict(seed=i,writer=source["writer"],source=source["tape"],
            **{k:"0"*64 for k in ("exam","repeat","tapes","code","proof")},
            heat=0,peak=0,first=0,second=0))
        for key in ip.c.GROUPS:
            for j in range(12):
                r=unedited[i,"taught",key,str(j)]
                for arm in ip.DRAW:
                    tag=dict(seed=i,group=key,j=j,draft=arm)
                    table["drafts"].append(dict(**tag,identity=r["named"],
                      **{n:r[n]for n in ("story","listed","ended","words","form","event","sum4","named","blocked")}))
                    for m in ip.MODES:
                        table["answers"].append(dict(**tag,version=m,reply=r["remember"],owner=r["final"],blocked=0))
    out=grade.summarize(table)
    assert all(r["distinct"]==0 and r["same"]+r["missing"]==96 for r in out["natural"])
    assert not any(r["specific"]or r["free"] for r in out["tests"])
    table["answers"][1]["owner"]=1-int(table["answers"][1]["owner"])
    try:grade.summarize(table)
    except AssertionError:pass
    else:raise AssertionError("accepted modified sham")
    print("INKPAIR identical replay and rejected corruption",len(table["answers"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
