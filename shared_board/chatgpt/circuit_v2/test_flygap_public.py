"""FLYGAP. Check frozen partners and all clock comparisons on public receipts."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flytaler_public import score,truth,d,table
CLOCKS=("ordinary","quiet","hold","both","slow")
PANELS=("fresh","broken","after","burst","blocked")
MODES=dict(slots=("hard","cross"),tied=("hard",))
CHECK="burst"


def grade(t):
    original={(r["seed"],r["arm"]):r for r in table("flytaler","runs")if r["course"]=="joint"}
    def arm(r):return (r["seed"],r["arm"])
    def tag(r):return arm(r)+(r["mode"],r["clock"],r["panel"])
    def key(r):return arm(r)+(r["mode"],r["panel"],r["j"])
    old={key(r):r for r in table("flytaler","blocks")if r["course"]=="joint"and r["panel"] in PANELS[:2]}
    deck=truth(d.pairs())
    have={}
    for r in t["runs"]:
        a=arm(r)
        assert a not in have
        v=original[a]
        assert r["source"]==v["replay"]and all(r[k]==v[k]for k in("rc","gru","relay"))
        have[a]=r
    sets=defaultdict(list)
    cmp={}
    def same(i,v):
        assert cmp.setdefault(i,v)==v,i
    for z in t["blocks"]:
        k=tag(z)
        i,a,m,g,p=k
        u=z["j"]
        assert z["events"]==12 and 0<=u<=5
        sets[k].append(u)
        for field in ("seen","judge","length"):
            same((p,u,field),z[field])
        # The crossed reader must see and emit the same contacts on either holder.
        for field in ("reader","levels"):
            same((i,a=="slots"and m=="hard",g,p,u,field),z[field])
        if p in PANELS[:2]and g=="ordinary":
            orig=old[key(z)]
            for field in ("seen","judge","length","events","reader","levels","states","answers","result"):
                assert z[field]==orig[field],field
        if p=="fresh":same((i,a,m,u,"active"),z["length"])
        else:
            same((i,a,m,u,"active"),z["length"]-70)
    resumes=set()
    for r in t["restore"]:
        k=tag(r)
        assert k not in resumes and r["panel"]==CHECK and r["j"]==0 and r["cut"]==14
        assert 0<=float(r["gap"])<.0001
        resumes.add(k)
    groups=defaultdict(list)
    for r in t["groups"]:groups[tag(r)].append(r)
    for i,a in sorted(have):
        for m in MODES[a]:
            success={}
            per={}
            by={}
            for g in CLOCKS:
                for p in PANELS:
                    k=(i,a,m,g,p)
                    assert sets.pop(k)==list(range(6))
                    if p==CHECK:resumes.remove(k)
                    obs=groups.pop(k)
                    if p=="blocked":assert all(v["answer"][:6]==v["answer"][6:]for v in obs)
                    mark=dict(seed=i,arm=a,mode=m,clock=g,panel=p)
                    v=score(mark,obs,deck)
                    per[g,p]={j for j,r in enumerate(obs)if r["answer"]==r["target"]}
                    success[g,p]={12*j+k for j,r in enumerate(obs)
                             for k,(x,y)in enumerate(zip(r["answer"],r["target"]))if x==y}
                    assert len(per[g,p])==v["whole"]and len(success[g,p])==v["final"]
                    def change(z):
                        return len(z[g,p]-z["ordinary",p]),len(z["ordinary",p]-z[g,p])
                    up,down=change(success)
                    add,lose=change(per)
                    by[g,p]=v
                    t["panels"].append(dict(**v,gained=up,lost=down,fixed=add,spoiled=lose))
                n=len(per[g,"fresh"])
                lost=max(n-len(per[g,p]) for p in PANELS[:-1])
                minimum=min(len(per[g,p])for p in PANELS[:-1])
                gains=[len(per[g,p])-len(per["ordinary",p])for p in ("broken","burst")]
                behind=len(per["ordinary","fresh"])-n
                harm=len(success["ordinary","fresh"]-success[g,"fresh"])
                gap=len(per[g,"burst"])-len(per[g,"blocked"])
                read=min(by[g,p]["reading"]for p in PANELS[:-1])
                good=int(minimum>=20 and lost<=2 and gap>=16 and harm<=2 and behind<=2 and read)
                t["decision"].append(dict(seed=i,arm=a,mode=m,clock=g,minimum=minimum,
                        lost=lost,contrast=gap,damage=harm,reduced=behind,broken=gains[0],
                        burst=gains[1],reads=read,stable=good,gain=int(good and min(gains)>=12)))
            after=len(per["both","after"])-len(per["hold","after"])
            quiet=min(len(per["both",p])-len(per["quiet",p])for p in ("broken","burst"))
            t["mechanism"].append(dict(seed=i,arm=a,mode=m,after=after,necessary=int(after>=6),
                 extras=by["hold","after"]["extra"]-by["both","after"]["extra"],quiet=quiet))
    assert not groups and not sets and not resumes


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","blocks","restore","groups"):t[k]=list(table("flygap",k))
    grade(t)
    for k in ("panels","decision","mechanism"):assert t[k]==list(table("flygap",k)),k
    print("FLYGAP",len(t["runs"]),len(t["groups"]),t["mechanism"])


if __name__=="__main__":check()
