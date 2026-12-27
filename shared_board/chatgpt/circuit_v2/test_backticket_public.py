"""BACKTICKET. Audit exact coincidences and diagnostic guesses on matched routes."""
from collections import defaultdict
from pathlib import Path
import sys,functools,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_returntrip_public as u
from test_returntrip_public import c,table
LEVELS=(1,2,4,8,16,32)
N=23
GROUPS=92
CASES=N*GROUPS
TYPES=("hard","soft")
SALT=6135827
SOURCES=("fits","origins","traces")
AFTER=("samples","decisions")


@functools.lru_cache(None)
def histories():
    data={(a,y):b for group in c.deck()for a,b,y in group}
    step={(a,b):y for group in c.deck()for a,b,y in group}
    assert len(data)==len(step)==N*N
    r=random.Random(SALT)
    train,test=[],[]
    used=set()
    for end in range(N):
        for j in range(8):
            orders=tuple(r.randrange(N)for _ in range(31))
            assert orders not in used
            used.add(orders)
            ans=[end]
            for k in orders:ans.append(step[ans[-1],k])
            first=[data[a,end]for a in range(N)]
            assert len(set(first))==N
            (train if j<4 else test).append((first,orders,ans))
    assert len(train)==len(test)==GROUPS
    return train,test


def agree(lower,upper):
    # Equal items of lower must have equal images in upper.
    link={}
    for a,b in zip(lower,upper,strict=True):
        if link.setdefault(a,b)!=b:return False
    return True


def audit(rows,tag):
    lookup={(int(v["leg"]),int(v["group"])):v for v in rows}
    assert len(rows)==len(lookup)==GROUPS*len(LEVELS)
    deck=histories()[1]
    previous={}
    report=[]
    for k in LEVELS:
        kept=right=maxima=merged=spread=separate=complete=ties=both=damaged=0
        for j,(_,_,ans)in enumerate(deck):
            z=lookup[k,j]
            labels=u.letters(z["identity"],N)
            # The class number is the smallest matching origin.
            assert all(label<=i and labels[label]==label for i,label in enumerate(labels))
            read=u.letters(z["guesses"],N)
            chosen=u.letters(z["out"],N)
            first=list(map(int,z["faults"].split(".")))
            assert len(first)==N and all(0<=v<=k for v in first)
            assert agree(labels,read)
            if j in previous:
                old,saved,last=previous[j]
                assert agree(old,labels)
                assert all(q==p if p else q==0 or q>last for p,q in zip(saved,first,strict=True))
            previous[j]=(labels,first,k)
            assert all(v==ans[k-1]if not f else v!=ans[k-1]if f==k else True
                       for v,f in zip(chosen,first,strict=True))
            unique=len(set(labels))
            score=sum(v==t for t,v in enumerate(read))
            assert score<=unique
            right+=score
            ties+=read.count(N)
            maxima+=unique
            merged+=int(unique==1)
            separate+=int(unique==N)
            kept+=first.count(0)
            spread+=chosen.count(ans[k-1])
            complete+=int(not any(first))
            both+=sum(not f and v==t for t,(v,f)in enumerate(zip(read,first,strict=True)))
            damaged+=sum(f==k for f in first)
        assert 0<=right<=maxima<=CASES and maxima>=GROUPS
        report.append(dict(**tag,leg=k,n=CASES,bound=maxima,all_lost=merged,
                    all_separate=separate,probe=right,tied=ties,through=kept,current=spread,
                    groups_all_right=complete,same=both,first_now=damaged))
    return report


def check(t):
    key=lambda v:(v["learner"],int(v["seed"]),v["arm"])
    rows=defaultdict(list)
    probes=defaultdict(list)
    records={}
    for k,v in (("origins",rows),("traces",probes)):
        for a in t[k]:v[key(a),a["carrier"]].append(a)
    ids=set()
    for z in t["fits"]:
        a=key(z)
        assert a not in ids and z["tasks"]==c.seal(histories())
        ids.add(a)
        f,i,m=a
        assert f in u.p.FAMILIES and i in (1,2,3) and m in u.ARMS
        if not int(z["done"]):continue
        for mode in TYPES:
            block=rows.pop((a,mode))
            tickets=probes.pop((a,mode))
            assert len(tickets)==len(LEVELS)and {int(v["leg"])for v in tickets}==set(LEVELS)
            assert all(int(v["state"])==(96 if f=="gru"else 160)for v in tickets)
            tag=dict(learner=f,seed=i,arm=m,carrier=mode)
            for v in audit(block,tag):
                records[f,i,m,mode,v["leg"]]=v
                t["samples"].append(v)
    assert not rows and not probes
    for f in u.p.FAMILIES:
        for mode in TYPES:
            for a in u.ARMS:
                def get(m,k):
                    return [records[f,i,m,mode,k]for i in (1,2,3)if (f,i,m,mode,k)in records]
                tail=get(a,32)
                if len(tail)!=3:continue
                fix,now=get("fixed",4),get(a,4)
                cost=int(all((v["probe"]-w["probe"])*10>=CASES for v,w in zip(fix,now)))if len(fix)==3 else -1
                t["decisions"].append(dict(learner=f,arm=a,carrier=mode,
                   impossible=int(all(v["bound"]*10<9*CASES for v in tail)),
                   combined=int(all(v["probe"]*10>=9*CASES and v["through"]*4>=3*CASES for v in tail)),
                   earlier=cost))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in SOURCES:t[k]=list(table("backticket",k))
    assert t["origins"]
    check(t)
    for k in AFTER:assert t[k]==list(table("backticket",k)),k
    print("BACKTICKET",len(t["fits"]),len(t["origins"]),t["decisions"])
