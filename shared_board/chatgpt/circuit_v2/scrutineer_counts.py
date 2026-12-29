"""SCRUTINEER. Score held accounts, both roles and actual decisions with no hindsight cutoff."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from scrutineer_cases import ARMS,FACTORS,ref,c,pin,audit,block
from handover_exam import target

MEASURES=("role","choice","exact","withheld","complete")
SIGNALS=("selected","site","depth","inner","mass","margin","drives")
SIZES=dict(role=4,choice=4,exact=4,withheld=8,complete=1)


def bits(group):
    assert len(group)==16
    assert [v["goal"]for v in group]==[0,1,2,1,0,1,3,1]*2
    role=choice=exact=withheld=0
    for k in range(0,16,4):
        a,w,b,x=group[k:k+4]
        if a["selected"]==0 and b["selected"]>=2:
            role|=1<<(k//4)
            if b["selected"]==b["goal"]:
                choice|=1<<(k//4)
                if b["inner"]and b["site"]==b["where"]and b["depth"]==b["length"]:
                    exact|=1<<(k//4)
        if w["selected"]==1:withheld|=1<<(k//2)
        if x["selected"]==1:withheld|=1<<(k//2+1)
    return dict(role=role,choice=choice,exact=exact,withheld=withheld,
                complete=int(exact==15 and withheld==255))


def tables(i,a,j,q,prior):
    seq=block(i,j)
    assert len(seq)==len(q)==384
    assert len({v["bank"]for v in q})==1
    table={}
    for (m,k,text,y,s),v in zip(seq,q,strict=True):
        assert (m,k,y,pin(text))==(v["mask"],v["k"],v["goal"],v["request"])
        assert (i,j)==(v["seed"],v["j"])
        w={z:v[a+"_"+z]for z in SIGNALS}
        assert 0<=w["mass"]<=1000000 and w["selected"]in (0,1,2,3)
        assert w["inner"]in (0,1)and 0<=w["depth"]<=6
        if y<2:assert not w["inner"]
        for b in (0,31):
            if ref(b,k)!=(m,k):continue
            r=prior[i,j,b,k]
            assert all(v[field]==r[field]for field in ("request","goal","bank"))
            assert all(r[a+"_"+field]==w[field]for field in SIGNALS)
        table[m,k]=dict(**w,goal=y,where=s,length=target(i,j,y)[1])
    for m in range(32):
        yield dict(seed=i,j=j,mask=m,arm=a,**bits([table[ref(m,k)]for k in range(16)]))


def tally(table,positions,t):
    trials=win=loss=0
    for j,a,b in positions:
        x=table[j,a][t]
        y=table[j,b][t]
        win+=(y&~x).bit_count()
        loss+=(x&~y).bit_count()
        trials+=SIZES[t]
    return trials,win,loss


def effects(i,a,table):
    views=[]
    for m in range(32):
        totals={k:sum(table[j,m][k].bit_count()for j in range(24))for k in MEASURES}
        views.append(dict(seed=i,arm=a,mask=m,**totals))
        if m>=16:assert all(views[m-16][k]==totals[k]for k in MEASURES[:3])
    result=[]
    for b,f in enumerate(FACTORS):
        bit=1<<b
        for t in MEASURES:
            if bit==16 and t in MEASURES[:3]:continue
            n=16 if t in MEASURES[:3]else 32
            # Single change from familiar, repair from fresh, then all single-change pairs.
            starts=[(j,0,bit)for j in range(24)]
            ends=[(j,n-1,n-1-bit)for j in range(24)]
            all_=[(j,m,m+bit)for j in range(24)for m in range(n)if not(m&bit)]
            size,up,down=tally(table,starts,t)
            _,back,worse=tally(table,ends,t)
            total,fixed,broken=tally(table,all_,t)
            assert down-up==views[0][t]-views[bit][t]
            assert back-worse==views[n-1-bit][t]-views[n-1][t]
            priority=int(a=="complete"and t in ("role","withheld")and
                         down-up>=24 and back-worse>=12 and broken>fixed)
            result.append(dict(seed=i,arm=a,factor=f,measure=t,size=size,
                        gains=up,losses=down,return_gains=back,return_losses=worse,
                        observations=total,fixed=fixed,broken=broken,priority=priority))
    return views,result


def analyse(runs,tests):
    ids=[r["seed"]for r in runs]
    assert ids and ids==sorted(set(ids))and set(ids)=={v["seed"]for v in tests}
    prior={(r["seed"],r["j"],int(r["panel"]=="fresh")*31,r["k"]):r for r in rows("tests","handover")
           if r["panel"]in c.PANELS}
    assert len(prior)>=24*32*len(ids)
    data={k:[]for k in ("groups","summary","effects")}
    for r in runs:
        i=r["seed"]
        assert r["exam"]==r["repeat"]and r["charge"]==0 and max(r["ms"],r["again"])<3600000
        q=[v for v in tests if v["seed"]==i]
        assert len(q)==9216 and r["deck"]==audit(i)and pin(q)==r["tests"]
        assert len({v["request"]for v in q})==9216
        for a in ARMS:
            group=[x for j in range(24)for x in tables(i,a,j,q[384*j:384*(j+1)],prior)]
            assert len(group)==768
            t={(v["j"],v["mask"]):v for v in group}
            views,both=effects(i,a,t)
            data["groups"].extend(group)
            data["summary"].extend(views)
            data["effects"].extend(both)
    return data


def verify():
    data=analyse(*[list(rows(k,"scrutineer"))for k in ("runs","tests")])
    for k,v in data.items():assert v==list(rows(k,"scrutineer")),k
    for r in data["effects"]:
        if r["arm"]=="complete"and r["measure"]in ("role","withheld"):
            print("SCRUTINEER",r["seed"],r["factor"],r["measure"],r["losses"]-r["gains"],
                  r["return_gains"]-r["return_losses"],r["broken"]-r["fixed"],r["priority"])


if __name__=="__main__":verify()
