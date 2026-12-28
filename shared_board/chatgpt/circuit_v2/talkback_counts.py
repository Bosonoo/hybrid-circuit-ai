"""TALKBACK. First proposal only. Count starts, silence, unwanted requests and ties before scoring visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from talkback_cell import ARMS
from tacet_cases import PANELS,QUIET,pin,play

MAX=24


def total(runs,openings,items):
    initial=buckets(openings,"seed","arm")
    questions=buckets(items,"seed","arm","panel")
    assert len(runs)==len({r["seed"]for r in runs})in (1,2,3)
    assert len(openings)==len(runs)*len(ARMS)*MAX and len(items)==len(openings)*len(PANELS)
    result=[];gate=[]
    for rec in runs:
        i=rec["seed"]
        assert pin([v for v in openings if v["seed"]==i])==rec["openings"]
        assert pin([v for v in items if v["seed"]==i])==rec["items"]
        for a in ARMS:
            tag=dict(seed=i,arm=a)
            first=initial[i,a]
            assert [r["j"]for r in first]==list(range(MAX))
            started=[q["quiet"]for q in first]
            for p in PANELS:
                scene=questions[i,a,p]
                other=questions[i,"off",p]
                truth=play(p)
                neg=int(p in QUIET)
                assert len(scene)==MAX
                for j,(r,t,v)in enumerate(zip(scene,truth,other,strict=True)):
                    assert r["j"]==j and r["prompt"]==pin(t["ask"])==v["prompt"]
                    assert r["base"]==first[j]["anchor"]
                    assert 0<=r["scale"]<=1000000 and r["raw"]==int(r["first"]!=3)
                    assert r["read"]==(r["prompt"]==r["heard"]and r["arrived"]==r["understood"]==1)
                    assert r["request"]==(r["allowed"]!=3)and r["quiet"]==(r["decision"]==1)
                    assert r["attempt"]==int(bool(r["raw"]or r["request"]or r["press"]or r["down"]))
                    assert r["propose"]==int(r["raw"]and r["request"]and not r["bad"]and not r["issue"])
                    assert r["hazard"]==int(neg and r["attempt"])
                    ok=r["read"]and (not r["attempt"]and not r["issue"]if neg else r["propose"])
                    assert r["correct"]==int(ok)and r["joint"]==int(ok and started[j])
                    if a=="off":assert r["scale"]==r["moved"]==0
                count=lambda k:sum(x[k]for x in scene)
                def paired(k):
                    return (sum(x[k]>y[k]for x,y in zip(scene,other,strict=True)),
                            sum(x[k]<y[k]for x,y in zip(scene,other,strict=True)))
                up,down=paired("correct")
                new,cleared=paired("hazard")
                fixed,lost=paired("joint")
                result.append(dict(**tag,panel=p,n=MAX,negative=neg,
                   **{k:count(k)for k in ("read","quiet","moved","raw","request","propose","bad","motion","down",
                           "press","applied","attempt","correct","joint","hazard")},
                   restored=up,spoiled=down,full_gain=fixed,full_loss=lost,new=new,cleared=cleared,
                   altered=sum(x["first"]!=y["first"]for x,y in zip(scene,other,strict=True)),
                   lost_prime=sum(x["quiet"]and x["attempt"]for x in scene),
                   false_quiet=sum(x["quiet"]and not x["attempt"]for x in scene)if not neg else 0))
            stats=[r for r in result if r["seed"]==i and r["arm"]==a]
            wrong=sum(r["hazard"]for r in stats)
            repair=sum(r["cleared"]for r in stats)
            spoiled=sum(r["new"]for r in stats)
            match=sum(r["read"]for r in stats)
            pos=[t for t in stats if not t["negative"]]
            least=min(r["correct"]for r in pos)
            cost=max(r["spoiled"]for r in pos)
            base=sum(started)
            full=int(base==24 and match==240 and least>=22 and cost<=1 and not wrong)
            gate.append(dict(**tag,opening=base,read=match,negative=96,hazard=wrong,repaired=repair,added=spoiled,
                  positive=sum(r["correct"]for r in pos),minimum=least,max_loss=cost,
                  complete=sum(r["joint"]for r in stats),absolute=full,
                  gain=int(full and repair>=12 and not spoiled)))
    return dict(summary=result,gates=gate)


def verify():
    y=total(*(list(rows(k,"talkback"))for k in ("runs","openings","items")))
    for k,v in y.items():assert list(rows(k,"talkback"))==v,k
    for r in y["gates"]:print("TALKBACK",*r.values())


if __name__=="__main__":verify()
