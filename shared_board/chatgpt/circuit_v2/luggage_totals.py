"""Public recomputation for all LUGGAGE answers, without a training dependency."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import luggage_cases as c

ALPHABET="abcdefghijklmnopqrsx"
KEY=("seed","arm","panel","mode")
REFERENCE=("prior","first","last","keyword")
EXPECTED=[c.targets(j)for j in range(64)]


def modes(a):
    return ("ordinary","route","travel","absent","noquestion","neither")+(
                   ()if a=="gru"else("zero","repeat"))


def encode(ys):
    assert len(ys)==64
    assert all(len(x)==8 and all(type(k)==int and -1<=k<19 for k in x)for x in ys)
    return "".join(ALPHABET[k]for row in ys for k in row)


def decode(t):
    assert len(t)==512
    base={v:(j if j<19 else -1)for j,v in enumerate(ALPHABET)}
    raw=[[base[k]for k in t[i:i+8]]for i in range(0,512,8)]
    assert encode(raw)==t
    return raw


def identify(guess):
    g=EXPECTED
    right=[[int(a==b)for a,b in zip(row,want,strict=True)]for row,want in zip(guess,g,strict=True)]
    solved={j for j,row in enumerate(right)if all(row)}
    stats=dict(zip(c.exam.QUERIES,map(sum,zip(*right)),strict=True))
    carry=[j for j in range(64)if not j&16]
    bases=[j for j in carry if not j&6]
    assert len(bases)==8
    hit={j for j in carry if right[j][4]}
    rooms={j for j in bases if all((j^t)in hit for t in (0,2,4,6))}
    belief=sum(right[j][4]*right[j][5]for j in range(64)if g[j][4]!=g[j][5])
    donor=sum(guess[j][4]==g[j^4][4]for j in carry)
    yes=dict(correct=sum(stats.values()),all8=len(solved),moved=len(hit),stationary=stats["location"]-len(hit),
             different=belief,quartets=len(rooms),donor=donor,**stats)
    factors=[]
    for bit,name in enumerate(c.exam.AXES):
        pairs=[(j,j^(1<<bit),t)for j in range(64)if not j&(1<<bit)for t in range(8)]
        active=[x for x in pairs if g[x[0]][x[2]]!=g[x[1]][x[2]]]
        holds=[x for x in pairs if g[x[0]][x[2]]==g[x[1]][x[2]]]
        assert len(pairs)==256 and bool(active)==(name!="travel")
        def both(t):return sum(right[j][u]*right[k][u]for j,k,u in t)
        factors.append(dict(factor=name,pairs=len(active),both=both(active),steady=len(holds),
                  preserved=both(holds),stable=sum(guess[j][u]==guess[k][u]for j,k,u in holds)))
    yes["passed"]=int(len(solved)>=48 and len(rooms)>=6 and belief>=12 and all(
             d["both"]*4>=3*d["pairs"]for d in factors))
    return yes,solved,rooms,hit,factors


def check(t,i):
    rows={(r["arm"],r["panel"],r["mode"]):r for r in t["answers"]if r["seed"]==i}
    arms=c.ARMS+REFERENCE
    solved={}
    carried={}
    widths={}
    passed={}
    for a in arms:
        versions=modes(a)if a in c.ARMS else ("ordinary",)
        for p in c.PANELS:
            for v in versions:
                k=a,p,v
                r=rows[k]
                values=decode(r["picks"])
                if a in REFERENCE:
                    assert values==c.shortcuts(p,a,next(z["bias"]for z in t["courses"]if z["seed"]==i))
                else:
                    assert r["ties"]==r["picks"].count("x")
                    assert len(r["levels"])==64 and float(r["minimum"])>=0.
                record={u:r[u]for u in KEY}
                stats,worlds,groups,moved,factors=identify(values)
                solved[k]=worlds
                carried[k]=moved
                widths[k]=groups
                passed[k]=stats["passed"]
                before=carried[a,p,"ordinary"]
                t["panels"].append(dict(**record,**stats,repaired=len(moved-before),lost=len(before-moved)))
                if v=="ordinary":
                    for factor in factors:t["factors"].append(dict(**record,**factor))
        full=set.intersection(*(solved[a,p,"ordinary"]for p in c.PANELS[1:]))
        strict=all(passed[a,p,"ordinary"]for p in c.PANELS[1:])and len(full)>=40
        t["overall"].append(dict(seed=i,arm=a,language=len(full),
                  transport=len(set.intersection(*(widths[a,p,"ordinary"]for p in c.PANELS[1:]))),
                  passed=int(strict)))
    assert len(rows)==sum(len(modes(a))if a in c.ARMS else 1 for a in arms)*len(c.PANELS)
    p="lesson"
    ref=widths["relay",p,"ordinary"]
    answer=decode(rows["relay",p,"route"]["picks"])
    follow=identify(answer)[0]["donor"]
    lost=len(carried["relay",p,"ordinary"]-carried["relay",p,"travel"])
    net=len(ref)-max(len(widths[a,p,"ordinary"])for a in ("repeat","pooled"))
    gru=len(ref)-len(widths["gru",p,"ordinary"])
    cost=len(ref)-len(widths["relay",p,"repeat"])
    works=len(ref)>=6 and net>=3 and gru>=1 and cost>=3 and follow>=24 and lost<=2
    broad=next(z["passed"]for z in t["overall"]if z["arm"]=="relay"and z["seed"]==i)
    t["decision"].append(dict(seed=i,groups=len(ref),lead=net,gru=gru,drop=cost,
              follows=follow,lost=lost,mechanism=int(works),transfer=broad,both=int(works and broad)))
