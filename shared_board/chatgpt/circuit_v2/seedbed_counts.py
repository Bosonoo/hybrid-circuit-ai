"""SEEDBED. Proposals and observed harms, before any annotation of their meaning."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seedbed_cases import ARMS,ACTIVE,SEEDS,LIMIT,PANELS,pin,seal,cases
from loom_counts import rows,buckets

FILES=("runs","items","charges")


def total(runs,items,charges):
    assert runs
    durations=buckets(charges,"seed")
    hands={x["seed"]:x for x in rows("hands","midscene")if x["arm"]=="compose"}
    answers=buckets(items,"seed")
    panels=[];deltas=[];budget=[]
    for report in runs:
        i=report["seed"]
        assert report["model"]==hands[i]["model"]and report["parent"]==hands[i]["exam"]
        assert report["deck"]==seal()and report["count"]==52733417
        items0=answers[i,]
        assert pin(items0)==report["items"]and pin(durations[i,])==report["charges"]
        assert {r["num"]for r in items0}==set(range(1+report["counted"]))
        fields=buckets(items0,"panel","arm")
        bill=buckets(durations[i,],"phase","panel","arm")
        for p in PANELS:
            jobs=cases(p)
            plain=fields[p,"ordinary"]
            for a in ARMS:
                hdr=dict(seed=i,panel=p,arm=a)
                g=fields[p,a]
                assert [(r["j"],r["draw"])for r in g]==[(k,n)for k in range(12)for n in range(4)]
                assert len({r["state"]for r in g+plain})==1
                for r,t in zip(g,plain,strict=True):
                    c=jobs[r["j"]]
                    assert r["prompt"]==pin(c["cue"])and r["heard"]==pin((c["base"],c["cue"]))
                    assert bool(r["num"])==(p in ACTIVE and r["pieces"]>0)
                    assert r["pieces"]+r["ended"]<=LIMIT
                    if a=="contrast"and r["draw"]==0:assert r==dict(t,arm=a)
                    if a=="held":assert r==dict(g[4*r["j"]],draw=r["draw"])
                blocks=list(buckets(g,"j").values())
                keys=("ready","pieces","ended","quiet","exact","facts","spoiled","invalid","reuse",
                      "all_parts","hits","changed","base_nll")
                summary={k:sum(r[k]for r in g)for k in keys}
                distinct=sum(len({r["reply"]for r in b if r["pieces"]})for b in blocks)
                panels.append(dict(**hdr,n=48,**summary,distinct=distinct,
                    facts_any=sum(any(r["facts"]for r in b)for b in blocks),
                    quiet_all=sum(all(r["quiet"]for r in b)for b in blocks),
                    other_all=sum(all(r["exact"]for r in b)for b in blocks),
                    different=sum(r["reply"]!=s["reply"]for r,s in zip(g,plain,strict=True))))
                for k in ("facts","exact","quiet","ended"):
                    up=sum(r[k]and not s[k]for r,s in zip(g,plain,strict=True))
                    down=sum(s[k]and not r[k]for r,s in zip(g,plain,strict=True))
                    deltas.append(dict(**hdr,key=k,up=up,down=down,net=up-down))
                for phase in ("exam","repeat"):
                    u=bill[phase,p,a]
                    assert len(u)==4-int(a=="contrast")
                    shared=[r for r in bill[phase,p,"ordinary"]if r["q"]==0]if a=="contrast"else[]
                    assert sorted(r["q"]for r in u+shared)==list(range(4))
                    budget.append(dict(**hdr,phase=phase,spent=sum(r["us"]for r in u),
                        equivalent=sum(r["us"]for r in u+shared),ticks=sum(r["ticks"]for r in u+shared)))
    return dict(summary=panels,change=deltas,costs=budget)


def verify():
    v=total(*(list(rows(k,"seedbed"))for k in FILES))
    for k,g in v.items():assert g==list(rows(k,"seedbed")),k
    print("SEEDBED mechanical replay",len(v["summary"]))


if __name__=="__main__":verify()
