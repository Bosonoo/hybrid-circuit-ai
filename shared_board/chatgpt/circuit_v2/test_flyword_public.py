"""Public case-by-case readout of FLYWORD and its protected controls."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import flybind_cases as d
ARMS=("full","private")
READERS=("rc","gru")
FORMS=("base","verb","join","both")
PANELS=("standard","spaced")


def grade(t):
    parents={(v["seed"],v["arm"]):v for v in table("flybind","runs")}
    def subset(f):
        for v in table("flybind",f):
            if v["panel"]in PANELS and v["arm"]in ARMS and v["reader"]in READERS:
                if f=="answers"and v["holder"]!="slots":continue
                yield v
    key=lambda v:tuple(v[f]for f in ("seed","arm","reader","panel","j"))
    refs={key(v):v for v in subset("reports")}
    out={(key(v),v["side"]):v for v in subset("answers")}
    labels=[tuple(d.target(p,w)for w in d.WORDS)for p in d.paired()]
    rows={key(v)+(v["form"],):v for v in t["trials"]}
    assert len(rows)==len(t["trials"])
    numbers={}
    logged=set()
    def keep(k,v):
        assert numbers.setdefault(k,v)==v
    for r in t["runs"]:
        i=r["seed"]
        assert i in (1,2,3) and i not in logged
        logged.add(i)
        for a in ARMS:
            base=parents[i,a]
            assert r["relay"]==base["slots"]and r[a]==base["replay"]
            for k in READERS:
                assert r[a+"_"+k]==base[k]
                ledger={}
                for n in PANELS:
                    t0={}
                    for f in FORMS:
                        tag=dict(seed=i,arm=a,reader=k,panel=n,form=f)
                        cnt=defaultdict(int)
                        detail=defaultdict(lambda:defaultdict(int))
                        for j,pair in enumerate(d.paired()):
                            block=(i,a,k,n,j)
                            z=rows.pop(block+(f,))
                            b=refs[block]
                            for q in ("seen","charge","levels","persons","empty"):
                                assert re.fullmatch("[a-f0-9]{64}",z[q])
                                keep(((n,j//8)if q=="seen"else (i,a,k,n,j//8),q,f),z[q])
                            if a=="private":
                                for q in ("persons","empty"):keep((block,q),z[q])
                            if f=="base":
                                assert all(z[q]==b[q]for q in ("opening","extra","seen","levels","charge"))
                            est=z["errors"]
                            assert re.fullmatch("[a-h]{144}",est)
                            before=t0[block]if f!="base"else z
                            if f=="base":
                                t0[block]=z
                                for pos,term in enumerate(("people","kind","both")):
                                    assert sum(bool((ord(c)-97)&(1<<pos))for c in est)==b[term]
                            cnt["opening"]+=z["opening"]
                            cnt["extra"]+=z["extra"]
                            for m,(v0,v)in enumerate(zip(before["errors"],est,strict=True)):
                                event=pair[(m%12)//6][m//12]
                                side=d.WORDS[int(event>=15)]
                                order="first"if (m//12+1+j)%2 else"last"
                                sub=detail[side,order]
                                sub["n"]+=1
                                for s,q in enumerate(("person","kind","both")):
                                    old=bool((ord(v0)-97)&(1<<s))
                                    now=bool((ord(v)-97)&(1<<s))
                                    for f0 in (cnt,sub):
                                        f0[q]+=now
                                        f0[q+"gain"]+=now and not old
                                        f0[q+"loss"]+=old and not now
                            oldok=all(before[w]==truth for w,truth in zip(d.WORDS,labels[j]))
                            ok=True
                            for w,truth in zip(d.WORDS,labels[j]):
                                s=z[w]
                                assert re.fullmatch("[abcdefx]{168}",s)
                                if f=="base":assert s==out[block,w]["values"]
                                cnt[w+"steps"]+=sum(c==v for c,v in zip(s,truth,strict=True))
                                cnt[w+"end"]+=s[-12:]==truth[-12:]
                                cnt[w+"all"]+=s==truth
                                ok &= s==truth
                            cnt["entire"]+=ok
                            cnt["won"]+=ok and not oldok
                            cnt["lost"]+=oldok and not ok
                        if a=="private":assert cnt["persongain"]==cnt["personloss"]==0
                        assert sum(c0["n"]for c0 in detail.values())==4608
                        for (side,o),stats in sorted(detail.items()):
                            t["clauses"].append(dict(**tag,side=side,order=o,**stats))
                        ledger[n,f]=dict(**tag,**cnt)
                        t["panels"].append(ledger[n,f])
                low={f:min(ledger[n,f]["entire"]for n in PANELS)for f in FORMS}
                delta=lambda f:sum(ledger[n,f]["kindgain"]-ledger[n,f]["kindloss"]for n in PANELS)
                target=delta("verb")
                other=delta("join")
                move=low["verb"]-low["base"]
                harm=max(ledger[n,"base"]["entire"]-ledger[n,"verb"]["entire"]for n in PANELS)
                t["decision"].append(dict(seed=i,arm=a,reader=k,**low,change=move,damage=harm,
                    net=target,other=other,interaction=delta("both")-target-other,
                    passed=int(target>=100 and target>other and move>=8 and harm<=2)))
    assert not rows


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for f in ("runs","trials"):t[f]=list(table("flyword",f))
    grade(t)
    for f in ("panels","clauses","decision"):assert t[f]==list(table("flyword",f))
    print("FLYWORD",len(t["runs"]),len(t["trials"]),[v for v in t["decision"]if v["reader"]=="rc"])


if __name__=="__main__":test()
