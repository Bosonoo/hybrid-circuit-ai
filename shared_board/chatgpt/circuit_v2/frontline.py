"""FRONTLINE. Retrospective. Compare verified free pieces with matched-prefix choices."""
import json,sys
from pathlib import Path
from itertools import takewhile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from firstbar_cases import Lexicon,pair,deck,pin,BRANCH,PAIRS,INTRO
from loom_counts import rows,buckets
from report import output

ARM=("uniform","select")
KEY=("seed","arm","j","pair","side")


def common(u,v):
    return sum(1 for _ in takewhile(lambda pair:pair[0]==pair[1],zip(u,v)))


def load(h,r):
    i,a=r["seed"],r["arm"]
    assert i in (1,2,3)and a in ARM
    root=h/"v2followspotlive28"/(a+str(i))
    assert root.resolve()==root
    t,u=[json.loads((root/(s+".json")).read_bytes())for s in ("exam","repeat")]
    p=t["proof"]
    assert p==u["proof"]and pin(p)==t["stamp"]==u["stamp"]==r["exam"]
    assert p["seed"]==i and p["arm"]==a and pin(p["events"])==r["events"]
    return p["events"]


def trace(h,r,lex):
    i,a=r["seed"],r["arm"]
    seen=load(h,r)
    for j,(_,roles,tasks,_)in enumerate(deck()):
        openings=[tuple(lex.pieces(("",intro+" * had the ~.","examine",roles[0],()))[0][:-1])for intro in INTRO]
        assert len(openings)==8 and len(set(openings))==8
        free={}
        for n,branch in enumerate(BRANCH[:-1]):
            q=seen[str(j-j%12)]["tasks"][branch]["output"]["tape"]["ids"][j%12]
            seq=tuple(v for v in q if v!=-1)
            assert seq and 3 not in seq[:-1]and list(seq)+[-1]*(len(q)-len(seq))==q
            free[n]=seq[:-1]if seq[-1]==3 else seq
            assert all(v>=8 and lex.legal[v]for v in free[n])
        for p,(left,right)in enumerate(PAIRS):
            check=pair(lex,j,p)
            prefix=check["prefix"]
            ordinary=openings[j%8]
            assert prefix[:len(ordinary)]==ordinary
            together=common(free[left],free[right])
            for side,n in enumerate((left,right)):
                prompt,target=tasks[n]
                sent=free[n]
                intro=next((b for b,x in enumerate(openings)if sent[:len(x)]==x),-1)
                matched=common(sent,prefix)
                ans=sent[matched]if matched<len(sent)else 3
                yield dict(seed=i,arm=a,j=j,pair=p,side=side,branch=BRANCH[n],group=check["group"],
                     case=pin(check),given=pin(prefix),lead=len(prefix),intro=len(ordinary),
                     choice=intro,matched=matched,together=together,emitted=ans,length=len(sent),
                     yes=check["choices"][side],no=check["choices"][1-side],
                     story=pin(sent),cue=pin(prompt),target=target)


def total(data):
    guided={(v["seed"],v["method"],v["j"],v["pair"],v["side"]):v
            for v in rows("items","followspot")if v["method"]in ARM and v["level"]=="final"}
    written={(v["seed"],v["arm"],v["j"],v["branch"]):v for v in rows("items","followspotlive")}
    joined=[];pairs=[];summary=[];changes=[]
    for v in data:
        i,a,j,p,t=key=tuple(v[k]for k in KEY)
        g=guided[key]
        u=written[i,a,j,v["branch"]]
        assert all(g[k]==v[k]for k in ("given","branch","lead","case","group","yes","no"))
        assert all(u[k]==v[k]for k in ("group","cue","story","target"))
        assert v["branch"]==BRANCH[PAIRS[p][t]]
        assert 0<=v["matched"]<=min(v["lead"],v["length"])and 0<=v["together"]<=v["length"]
        reached=int(v["lead"]==v["matched"])
        top=int(g["rank"]==1 and g["sole"])
        right=int(reached and v["emitted"]==v["yes"])
        joined.append(dict(**v,win=g["win"],top=top,reached=reached,right=right,
                  any_intro=int(v["choice"]>=0),expected=int(v["choice"]==j%8),
                  miss_before=int(v["matched"]<v["intro"]),miss_during=int(v["intro"]<=v["matched"]<v["lead"]),
                  wrong_next=int(reached and g["best"]!=v["emitted"]),problem=u["problem"],
                  strict=u["strict"],facts=u["facts"],whole=u["whole"],margin=g["margin"]))
    for (i,a,j,p),block in buckets(joined,*KEY[:-1]).items():
        left,right=block
        assert left["together"]==right["together"]and left["yes"]==right["no"]and left["no"]==right["yes"]
        assert left["given"]==right["given"]and left["side"]==0 and right["side"]==1
        same=int(left["story"]==right["story"])
        equal=int(left["length"]==right["length"]==left["together"])
        assert same==equal
        outcomes={k:int(left[k]and right[k])for k in ("win","top","reached","right","expected",
                                              "any_intro","facts","problem","strict","whole")}
        pairs.append(dict(seed=i,arm=a,j=j,pair=p,group=left["group"],same=same,
            common=left["together"],before=int(left["together"]<left["intro"]),
            shared=int(left["together"]>=left["intro"]),**outcomes))
    by=buckets(pairs,"seed","arm","group")
    for i in sorted({v["seed"]for v in pairs}):
        for k,n in (("cue",72),("fresh",72),("change",24)):
            for a in ARM:
                block=by[i,a,k]
                assert len(block)==n
                for condition in ("all","win","top"):
                    group=[v for v in block if condition=="all"or v[condition]]
                    def count(y):return sum(v[y]for v in group)
                    summary.append(dict(seed=i,arm=a,group=k,when=condition,n=len(group),
                       **{t:count(t)for t in ("win","top","expected","any_intro","reached","right","facts",
                           "problem","strict","whole","same","before","shared")}))
            for outcome in ("win","top","reached","right","problem","whole","same","facts"):
                x=by[i,"uniform",k]
                y=by[i,"select",k]
                assert [(r["j"],r["pair"])for r in x]==[(s["j"],s["pair"])for s in y]
                def diff(u,v):return sum(q[outcome]<r[outcome]for q,r in zip(u,v,strict=True))
                changes.append(dict(seed=i,group=k,measure=outcome,n=n,up=diff(x,y),down=diff(y,x)))
    return dict(items=joined,pairs=pairs,summary=summary,changes=changes)


def verify():
    data=list(rows("traces","frontline"))
    results=total(data)
    assert all(v==list(rows(k,"frontline"))for k,v in results.items())
    for x in results["summary"]:
        if x["group"]=="change":print("FRONTLINE",*x.values())
    print("Reached but next disagreed",sum(v["wrong_next"]for v in results["items"]))


if __name__=="__main__":
    assert not sys.flags.optimize
    if "--record"in sys.argv:
        home=Path(sys.argv[1])
        table=[]
        for r in rows("runs","followspotlive"):
            table.extend(trace(home,r,Lexicon(home,r["seed"])))
        for k,seq in dict(traces=table,**total(table)).items():
            for n in range(0,len(seq),384):output(f"frontline_{k}_{n//384+1:03d}.csv",seq[n:n+384])
    verify()
