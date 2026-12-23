"""Recount training and exam predictions without model files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlink_cases as c

ALPHABET="0123456789xy-"
OPERATIONS=("ordinary","sham","erased","owner","issue","privileged")


def encode(y):
    assert all(len(row)==2 and all(type(t)is int and -1<=t<12 for t in row)for row in y)
    return "".join(ALPHABET[t]for row in y for t in row)


def decode(y):
    assert len(y)>0 and len(y)%2==0
    return [tuple(-1 if k=="-"else ALPHABET.index(k)for k in y[m:m+2])for m in range(0,len(y),2)]


def stats(y,labels,ordinary,mate=None):
    assert len(y)==len(labels)==len(ordinary) and len(y)%4==0
    def correct(k):return y[k]==labels[k]
    return dict(n=len(y),people=sum(x[0]==r[0]for x,r in zip(y,labels)),
         tools=sum(x[1]==r[1]for x,r in zip(y,labels)),
         pairs=sum(correct(j)for j in range(len(y))),
         groups=sum(all(correct(t)for t in range(j,j+4))for j in range(0,len(y),4)),
         repairs=sum(x==r!=z for x,r,z in zip(y,labels,ordinary)),
         spoils=sum(x!=r==z for x,r,z in zip(y,labels,ordinary)),
         tied=sum(-1 in x for x in y),
         unique_names=len({p for p,t in y if p>=0}),
         tools_missed=sum(v!=b for (_,v),(_,b)in zip(ordinary,labels)),
         missed_recovered=sum(v!=b and p==a for (_,v),(a,b),(p,_)in zip(ordinary,labels,y)),
         donor=sum(y[t]==labels[t^mate]for t in range(len(y)))if mate else 0)


def score(t,i):
    lessons=c.practice(i)
    expected={p:[(a,b)for s,a,b in rows]for p,rows in c.decks(i).items()}
    prior=[(a,b) for s,a,b in lessons]
    raw=[v for v in t["results"]if int(v["seed"])==i]
    data={(r["arm"],r["panel"],r["mode"]):decode(r["picks"])for r in raw}
    assert len(data)==len(raw)==len(c.PANELS)*(len(OPERATIONS)*3+1)
    counts={}
    for a in c.MODES:
        training=sorted((r for r in t["practice"]if int(r["seed"])==i and r["arm"]==a),
                    key=lambda r:int(r["start"]))
        assert [int(u["start"])for u in training]==list(range(0,4096,128))
        trained=decode("".join(z["picks"]for z in training))
        t["learned"].append(dict(seed=i,arm=a,**stats(trained,prior,trained)))
        for p in c.PANELS:
            orig=data[a,p,"ordinary"]
            assert len(orig)==len(expected[p])
            for mode in (("ordinary",)if a=="gru"else OPERATIONS):
                marks=data[a,p,mode]
                assert len(marks)==len(orig)
                if mode=="sham":assert marks==orig
                if mode in ("erased","owner"):assert [v for u,v in marks]==[v for u,v in orig]
                if mode=="issue":assert [v for u,v in marks]==[orig[j^2][1] for j in range(len(orig))]
                mate={"owner":1,"issue":2}.get(mode)
                for fresh in range(1+int(p!="lesson")):
                    keep=slice(40,None)if fresh else slice(40)
                    row=stats(marks[keep],expected[p][keep],orig[keep],mate)
                    counts[a,p,mode,fresh]=row
                    t["panels"].append(dict(seed=i,arm=a,panel=p,mode=mode,new=fresh,**row))
    def get(p,a="both",k="pairs",mode="ordinary",fresh=0):return counts[a,p,mode,fresh][k]
    low=min(get(p)for p in c.NEED)
    groups=min(get(p,k="groups")for p in c.NEED)
    pool=min(get(p)-get(p,"pool")for p in c.NEED)
    gru=min(get(p)-get(p,"gru")for p in c.NEED)
    reverse=get("reverse")-get("reverse","past")
    novel=min(get(p,fresh=1)for p in ("common","far"))
    donor=min(get("common",k="donor",mode=v)for v in ("owner","issue"))
    drop=min(get("common")-get("common",mode=v)for v in ("owner","issue"))
    success=low>=32 and groups>=6 and min(pool,gru)>=12 and reverse>=8 and novel>=3 and donor>=24 and drop>=16
    t["decision"].append(dict(seed=i,minimum=low,groups=groups,pool=pool,gru=gru,reverse=reverse,
           novel=novel,donor=donor,loss=drop,passed=int(success)))
