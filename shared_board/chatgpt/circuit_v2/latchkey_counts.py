"""LATCHKEY. Standalone recount without Torch, text submissions or checkpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from latchkey_cases import PANELS,KINDS,MODES,ARMS,contacts,pin,deck

DECK="240b353c589fbb1a4475083b6efdab6e4044fc3006ad7bff0a68efceba95449c"
QUESTIONS="d961fe70582eac7992a4a868f95698af96f9592f67d5d5f53a4a07daab340dfe"


def count(runs,items):
    exam=contacts()
    assert pin(deck())==DECK and pin(exam)==QUESTIONS
    controls=buckets(rows("fits","threader2"),"seed","arm")
    per=buckets(items,"seed","arm")
    assert len(per)==len(runs)==6 and set(per)==set(controls)=={(r["seed"],r["arm"])for r in runs}
    summary=[]
    test=[]
    for r in runs:
        i,a=key=r["seed"],r["arm"]
        src,=controls[key]
        assert src["model"]==r["model"]and src["writer"]==r["writer"]and r["deck"]==DECK
        raw=per[key]
        assert pin(raw)==r["items"]
        for j,((g,u,z,k,t0,h,s,y,v),x)in enumerate(zip(exam,raw,strict=True)):
            assert (j,g,u,t0,k,h,pin(s),y,v)==tuple(x[q]for q in
                    ("j","group","row","member","kind","role","prompt","label","expected"))
            assert 0<=x["act"]<=4 and x["still"]==x["sham"]and x["correct"]==int(y==x["act"]and not x["tie"])
            assert all(-1<=x[m]<=52 for m in MODES)
        groups=buckets(raw,"group","kind")
        parts=[]
        for g,panel in enumerate(PANELS):
            for kind in KINDS:
                lines=groups[g,kind]
                assert len(lines)==192
                groups2=list(zip(lines[::2],lines[1::2],strict=True))
                assert all(x["member"]==y["member"]and x["role"]==0 and y["role"]==1 for x,y in groups2)
                paired=[x["correct"]*y["correct"]for x,y in groups2]
                def sites(m):
                    return [int(kind!="quiet"and x[m]==x["expected"]and y[m]==y["expected"])for x,y in groups2]
                def both(f):return [p*q for p,q in zip(paired,f)]
                old=sites("still")
                # The unrelated field, when available, has no matching word by construction.
                for m in MODES:
                    new=sites(m)
                    base=both(old)
                    now=both(new)
                    tag=dict(seed=i,arm=a,panel=panel,kind=kind,mode=m)
                    q=dict(**tag,actions=sum(paired),single=sum(x["correct"]for x in lines),
                           focus=sum(new),joint=sum(now),prior=sum(x[m]==0 for x in lines),
                           gain=sum(x<y for x,y in zip(old,new)),lost=sum(x>y for x,y in zip(old,new)),
                           over=sum(new)-sum(old),vs_wrong=sum(new)-sum(sites("wrong")),
                           vs_flat=sum(new)-sum(sites("flat")),usable=sum(now)-sum(base),
                           retain=sum(x>y for x,y in zip(base,now)),hot=sum(x["hot"]for x in lines),
                           false_site=sum(x["extra"]>0 for x in lines))
                    summary.append(q)
                    if m=="field":parts.append(q)
        gains=[v for v in parts if v["kind"]=="named"and v["panel"]!="common"]
        other=[v for v in parts if v not in gains and v["kind"]!="quiet"]
        assert len(gains)==2 and len(other)==7
        caught=all(v["focus"]>=72 and min(v["over"],v["vs_wrong"])>=24 for v in gains)
        stable=all(v["lost"]<=4 for v in other)
        transferred=all(v["usable"]>=16 for v in gains)
        test.append(dict(seed=i,arm=a,novel=int(caught),stable=int(stable),signal=int(caught and stable),
                         qualify=int(transferred)))
    n=sum(u["qualify"]for u in test if u["arm"]=="rc")
    return dict(summary=summary,decisions=test,gate=[dict(starts=n,admit=int(n>=2))])


def verify():
    work=count(list(rows("runs","latchkey")),list(rows("items","latchkey")))
    for k,v in work.items():assert v==list(rows(k,"latchkey")),k
    print("LATCHKEY",work["decisions"],work["gate"])
    return work


if __name__=="__main__":verify()
