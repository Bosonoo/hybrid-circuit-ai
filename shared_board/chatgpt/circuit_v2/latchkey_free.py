"""Free answers from the LATCHKEY writers. No token input or answer key for the acting code."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from latchkey_counts import DECK
from latchkey_cases import PANELS,ARMS,deck,pin
from loom_counts import buckets,rows
LABEL="latchkey"
STYLES=("still","field")
SCORES=("opened","named","placed","both","rival","fresh","quiet","raw","spoken","bad","ended",
        "address","action","usable","complete")


def total(runs,cases):
    assert runs and pin(deck())==DECK
    data=buckets(cases,"seed","arm")
    assert set(data)=={(r["seed"],r["arm"])for r in runs}and len(data)==len(runs)
    origins=buckets(rows("runs",LABEL),"seed","arm")
    summary=[]
    changes=[]
    for r in runs:
        i,a=key=r["seed"],r["arm"]
        assert a in ARMS and origins[key][0]["exam"]==r["probe"]
        raw=data[key]
        assert len(raw)==576 and pin(raw)==r["items"]
        table=buckets(raw,"panel","mode")
        for g,p in enumerate(PANELS):
            tag=dict(seed=i,arm=a,panel=p)
            indicators=[]
            measures=[]
            for m in STYLES:
                v=table[p,m]
                assert len(v)==96 and [(x["row"],x["item"])for x in v]==list(divmod(j,2)for j in range(96))
                for x in v:
                    assert x["both"]==x["named"]*x["placed"]
                    assert x["complete"]==int(x["both"]and x["ended"]and not(x["raw"]or x["spoken"]or x["bad"]))
                    assert not(x["rival"]and x["both"])
                pairs=[z["both"]for z in v]
                indicators.append(pairs)
                score={k:sum(y[k]for y in v)for k in SCORES}
                score["accounts"]=sum(x["complete"]*y["complete"]for x,y in zip(v[::2],v[1::2],strict=True))
                summary.append(dict(**tag,mode=m,**score))
                measures.append(score)
            x,y=indicators
            gain=sum(u<z for u,z in zip(x,y))
            spoil=sum(u>z for u,z in zip(x,y))
            before,now=measures
            safe=not(now["raw"]or now["spoken"]or now["bad"])
            ok=(spoil<=4 if p=="common"else now["both"]>=72 and gain-spoil>=24)
            assert gain-spoil==now["both"]-before["both"]
            changes.append(dict(**tag,before=sum(x),after=sum(y),repaired=gain,spoiled=spoil,net=gain-spoil,
                         safe=int(safe),opposite=now["accounts"],passed=int(ok and safe and now["accounts"]>=36)))
    return dict(general=summary,paired=changes)


def verify():
    out=total(list(rows("writers",LABEL)),list(rows("answers",LABEL)))
    for k,v in out.items():assert v==list(rows(k,LABEL))
    for x in out["paired"]:
        if x["arm"]=="rc":print(x)


if __name__=="__main__":verify()
