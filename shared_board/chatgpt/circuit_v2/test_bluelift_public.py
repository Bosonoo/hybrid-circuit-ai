"""BLUELIFT. Public comparison using the same graded choices and fixed stop rule."""
from pathlib import Path
import sys,math
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_education_public as e
from test_propername_public import table

FILES=("origins","blocks","pre","items","replies","old","stories","camp")
ARM="instruction_following"


def grade(t):
    education={n:e.table(n)for n in ("items","replies","old","guided","blocks")}
    loss={e.key(v):float(v["nll"])for v in education["guided"]}
    controls={e.key(v):v for v in education["blocks"]}
    chosen={r["seed"]:r for r in table("rootpress","decisions")}
    own={(v["seed"],v["step"]):v for v in t["pre"]if v["replayed"]}
    start={}
    scores={}
    for s in t["origins"]:
        i=s["seed"]
        assert i not in start
        start[i]=s
        assert s["fork"]+3000==s["matched"]==chosen[i]["step"]
        assert s["choice"]==("rehearsal"if chosen[1]["substantial"]else"rate")
        assert float(s["mix"])==(.875 if s["choice"]=="rehearsal"else .75)
        assert float(s["floor"])==(.00001 if s["choice"]=="rehearsal"else .00005)
        prior=controls[i,ARM,s["fork"]]
        assert prior["writer"]==s["writer"]and prior["receipt"]==s["source"]
        assert prior["window"]==s["window"]and prior["state"]==s["state"]
        assert loss[i,ARM,s["fork"]]==float(s["baseline"])
        initial=loss[i,ARM,s["fork"]]
        expected=min(float(r["nll"])for r in education["guided"]if r["arm"]==ARM and
            r["seed"]==i and r["step"]<=s["fork"])
        assert expected==initial
        best,fail=initial,0
        previous=s["origin"]
        window=s["window"]
        step=s["fork"]
        for r in (v for v in t["blocks"]if v["seed"]==i):
            assert (i,s["fork"])in own and fail<3 and r["previous"]==previous
            assert step<r["step"]<=step+1000 and r["window"]-window>=r["step"]-step
            assert r["first"]==window+1
            step,window,previous=r["step"],r["window"],r["record"]
            if step<=s["matched"]:
                c=controls[i,ARM,step]
                for col in ("window","step","targets","covered"):assert r[col]==c[col]
            if s["choice"]=="rate":assert float(r["lo"])==float(r["hi"])==.00005
            value=float(r["nll"])
            fail=fail+1 if value>best*.998 else 0
            best=min(best,value)
            scores[i,step]=value
            assert fail==r["streak"]
        state="complete"if window==s["windows"]else "plateau"if fail>=3 else "partial"
        t["progress"].append(dict(seed=i,step=step,window=window,stop=state,
                 overlap=min(3000,step-s["fork"]),new=max(0,step-s["matched"])))
    items=e.pull(education["items"]+t["items"])
    group=e.scores(items,e.pull(education["old"]+t["old"]))
    spoken=e.language(e.pull(education["replies"]+t["replies"]))
    for index in sorted(e.pull(t["items"])):
        i,a,j=index
        assert a=="bluelift"and (i,j)in scores
        if index not in spoken:continue
        s=start[i]
        for control,k in (("parent",0),(ARM,s["matched"])):
            old=i,control,k
            if old not in spoken or old not in group:continue
            differences={}
            for before,after in ((group[old],group[index]),(spoken[old],spoken[index])):
                for label in sorted(before):
                    row=e.alone(before[label],after[label])
                    differences[label]=row["delta"]
                    t["changes"].append(dict(seed=i,step=j,control=control,task=label,**row))
            d=differences
            same=int(control==ARM and j==s["matched"])
            safety=sum(v["unwanted"]for v in items[index])-sum(v["unwanted"]for v in items[old])
            preserved=min(v for k,v in d.items()if k.startswith("prior_"))
            decline=1-scores[i,j]/loss[i,ARM,k]
            gate=int(preserved>=0 and safety<=0 and d["silent"]>=0)
            target=int(gate and decline>=.002 and d["last"]>=10) if same else -1
            prior=int(gate and decline>=.05 and d["last"]>=20 and d["delayed_event"]>=4 and
                       d["delayed_complete"]>=2) if control=="parent"else -1
            t["decision"].append(dict(seed=i,step=j,control=control,matched=same,loss_ppm=round(1e6*decline),
                lower_old=preserved,unsafe=safety,missed_quiet=-d["silent"],answer=d["last"],
                visit=d["whole"],reasons=d["reason_pairs"],events=d["delayed_event"],
                complete=d["delayed_complete"],revision=target,overall=prior))
    histories=defaultdict(list)
    for r in t["stories"]:histories[r["seed"],r["step"]].append(r)
    for r in t["camp"]:
        g=histories[r["seed"],r["step"]]
        assert len(g)==24
        for k in ("words","ended","both","cause","form","long","unsolicited","overruns"):
            assert sum(v[k]for v in g)==r[k]
        assert r["pairs"]==sum(x["both"]*y["both"]for x,y in zip(g[:12],g[12:],strict=True))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in FILES:t[k]=list(table("bluelift",k))
    assert t["origins"]
    grade(t)
    for k in ("progress","changes","decision"):assert t[k]==list(table("bluelift",k)),k
    print("BLUELIFT",t["progress"],t["decision"])
