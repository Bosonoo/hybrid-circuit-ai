"""TWINLOCK. Post-hoc paired wording audit on already recorded contacts. No model access."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twinlock_counts import t,rows,buckets,contrast,judge
from report import output


def parts(g):
    a,b,c=g
    assert len(g)==3 and [r["k"]for r in g]==[0,1,2]
    return dict(opening=all(r["opening"]for r in g),repeat=all(r["copy"]for r in g),
                repeat_intent=all(r["repeat_mode"]==2 for r in g),
                repeat_site=all(r["repeat_site"]for r in g),
                repeated_word=all(r["repeat_word"]for r in g),
                path=all(r["meaning"]==5 for r in g),path_site=all(r["site"]for r in g),
                both=all(r["both"]for r in g),two=a["right"]*b["right"],
                endpoint=a["exact"]*b["exact"],absent=c["right"],withheld=not c["answer"],
                cancel=all(r["cancel"]for r in g),silent=all(r["withdrew"]for r in g),
                complete=all(r["success"]for r in g))


def audit():
    items=buckets(rows("worlds","twinlock"),"seed","arm","course","channel")
    for key,entries in sorted(items.items()):
        i,a,v,ch=key
        if ch!="live":continue
        judge({},entries)
        panel=buckets(entries,"panel","j")
        for split,d in (("short",0),("long",1),("all",2)):
            data=[]
            for p in (("short","long")if d==2 else (split,)):
                for j in range(48):
                    u,w=[sorted(panel[z,j],key=lambda r:r["k"])for z in (p,p+"_new")]
                    assert [r["history"]for r in u]==[r["history"]for r in w]
                    assert u[0]["ask"]!=w[0]["ask"]
                    data.append((parts(u),parts(w)))
            size=len(data)
            for name in data[0][0]:
                x,y=zip(*[(u[name],w[name])for u,w in data])
                win,lose=contrast(y,x)
                assert sum(y)-sum(x)==win-lose
                yield dict(seed=i,arm=a,course=v,scope=split,metric=name,n=size,
                           practice=sum(x),wording=sum(y),plus=win,minus=lose,
                           stay=sum(y)-win,fail=size-sum(x)-win)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    lines=list(audit())
    if sys.argv[1:]==["write"]:
        for k in range(0,len(lines),480):
            output(f"twinlock_pairs_{k//480+1:03d}.csv",lines[k:k+480])
    assert len(lines)==3*2*3*3*15 and lines==list(rows("pairs","twinlock"))
    for s in dict.fromkeys(z["metric"]for z in lines):
        block=[z for z in lines if z["metric"]==s and z["scope"]=="all"and
               z["arm"]=="rc"and z["course"]=="crossed"]
        print(s,*(sum(r[m]for r in block)for m in ("practice","wording","plus","minus")))
