"""WINGDRIFT proof references and numerical write contributions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wingdrift_run as r
from test_wingdrift_public import judge

H=report.DATA


def sig(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not(H/p/"replay.json").exists():continue
        b,c=[report.read(p/(v+".json"))for v in ("exam","replay")]
        v=b["proof"]
        assert v==c["proof"]and v["scripts"]==r.scripts() and v["seed"]==i
        for name,q in sorted(v["runs"].items()):
            k,a=name.split("_")
            o=r.r.site(Path(),i,k,a)
            x,y=[report.read(o/(v+".json"))["proof"] for v in ("exam","replay")]
            assert x==y and q["source"]==sig(o/"exam.json") and q["replay"]==sig(o/"replay.json")
            assert q["weights"]==r.digest(H/o/"parameters.f32")
            tag=dict(seed=i,kind=k,arm=a)
            for key,z in sorted(q["values"].items()):
                l,m=key.split("_")
                u=z["result"]
                if a==l:assert u==x["results"]["fresh_"+m]
                else:assert u["world"]==x["results"]["fresh_"+m]["world"]
                stats=u["stats"]
                head=dict(**tag,later=l,panel=m,weights=q["weights"],hand=q["hand"],source=q["source"],
                      parent=q["replay"],fit=sig(p/"exam.json"),again=sig(p/"replay.json"),
                      scripts=r.signature(v["scripts"]),seconds=b["seconds"],replay_seconds=c["seconds"],
                      states=r.signature(z["states"][:5]),first=z["first"],initial=z["states"][0],
                      world=u["world"],evidence=u["evidence"],error=z["error"],won=stats["complete"],
                      acquired=stats["initial"],choice=stats["choice_groups"],valid=stats["valid_pairs"],
                      held=stats["held"],stray=stats["out"],individual=stats["individuals"],
                      clicks=stats["executed"],**{"bits_"+k:"p"+s for k,s in u["pairs"].items()})
                assert len(z["states"])==r.LENGTHS[m]
                t["runs"].append(head)
                assert len(z["details"])==(9 if m=="eight"and a==l else 0)
                for n,rows in enumerate(z["details"]):
                    assert len(rows)==256
                    for j,values in enumerate(rows):
                        t["traces"].append(dict(**tag,j=j,lesson=n,**dict(zip(
                          ("total","first","later","write","loss","seen","error"),values,strict=True))))
    judge(t)
    return t


def emit():
    t=collect()
    for name,entries in t.items():
        for j in range(0,len(entries),3600):
            report.output("wingdrift_%s_%03d.csv"%(name,j//3600+1),entries[j:j+3600])
    print("WINGDRIFT",len(t["runs"]),len(t["traces"]))


if __name__=="__main__":emit()
