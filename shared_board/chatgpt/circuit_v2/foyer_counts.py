"""FOYER. Paired training receipts, autonomous scores and clean-room totals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,TESTS,pair,delta
ARMS=("fast","slow")
DEPTH=dict.fromkeys(ARMS,12)
STUDY="foyer"
import promptbook_counts as test
COMPARE=(("slow","fast"),("slow","slow_cut"),("fast","fast_cut"),
         ("fast","before"),("slow","before"))
DOSES=((731758,1104896,250837,53167),(733728,1105408,250963,53100),
       (732693,1102336,251411,53314))


def training(fits,steps):
    data=buckets(steps,"seed","arm")
    assert len(data)==len(fits)and fits
    pairs={}
    for r in fits:
        i,a=tag=r["seed"],r["arm"]
        assert a in ARMS and i in (1,2,3)
        x=data[tag]
        assert r["layer"]==DEPTH[a] and r["first"]==ARMS.index(a)
        assert r["total"]==52713110 and r["adjust"]==4734929 and r["replay"]==10
        assert [v["j"]for v in x]==list(range(1,641))
        assert all(v["ticks"]%256==0 and v["live"]<=v["ticks"]for v in x)
        assert pin(x)==r["series"]
        assert [v["j"]for v in x if v["probe"]]==[1,100,110,320,640]
        ref,=[u for u in rows("writers","keystone")if u["seed"]==i and u["arm"]=="before"]
        assert ref["model"]==r["anchor"]
        assert tuple(sum(s[k]for s in x)for k in ("live","ticks","pieces","marked"))==DOSES[i-1][:4]
        pairs[tag]=r
    for (i,a),r in pairs.items():
        for b in ARMS:
            if (i,b)not in pairs:continue
            s=pairs[i,b]
            assert all(r[k]==s[k]for k in ("start","prior","fixed","placement","alpha","package","material"))
            assert [u["ticks"]for u in data[i,a]]==[u["ticks"]for u in data[i,b]]
            if a!=b:
                assert (r["course"],r["tokens"])==(s["course"],s["tokens"])
                assert [u["sample"]for u in data[i,a]]==[u["sample"]for u in data[i,b]]
                assert data[i,a][0]["loss"]==data[i,b][0]["loss"]
            else:
                assert (r["course"],r["tokens"])==(s["course"],s["tokens"])
                for key in ("live","pieces","marked"):
                    assert [u[key]for u in data[i,a]]==[u[key]for u in data[i,b]]
    return pairs


def total(fits,steps,writers,answers,exams,items):
    paired=training(fits,steps)
    assert pin(deck())==PIN
    runs=buckets(writers,"seed","arm")
    tests=buckets(answers,"seed","arm")
    assert len(runs)==len(tests)==len(writers)
    tables=[]
    changes=[]
    for (i,a),single in runs.items():
        r,=single
        fit=paired[i,a.removesuffix("_cut")]
        assert r["base"]==fit["anchor"]
        assert r["n"]==52713110 and r["deck"]==PIN and r["learned"]==fit["model"] and r["last"]==fit["final"]
        x=tests[i,a]
        assert pin(x)==r["items"]and [v["j"]for v in x]==list(range(48))
        assert all(v["mode"]=="both"for v in x)
        values={k:sum(v[k]for v in x)for k in KEYS}
        for k in ("prior","fields","story","complete"):
            values[k+"_pairs"]=sum(pair([v[k]for v in x]))
        tables.append(dict(seed=i,arm=a,**values))
    export=dict(summary=tables)
    if not writers:return export
    assert {k for k in runs}=={(r["seed"],r["arm"])for r in exams}
    for r in exams:
        t,=runs[r["seed"],r["arm"]]
        assert all(r[k]==t[k]for k in ("model","exam"))
    value=test.total(exams,items)
    export.update({"choice_"+k:v for k,v in value.items()})
    earlier=[r for r in rows("answers","keystone")if r["arm"]=="before"]
    tests.update(buckets(earlier,"seed","arm"))
    prompts=buckets([*items,*rows("items","promptbook")],"seed","arm","group")
    for i in (1,2,3):
        for new,old in COMPARE:
            if (i,new)not in tests or (i,old)not in tests:continue
            left=tests[i,old]
            right=tests[i,new]
            assert [r["ask"]for r in left]==[r["ask"]for r in right]
            if old!="before":
                assert all(runs[i,new][0][k]==runs[i,old][0][k]for k in ("carry","read","purpose","source"))
                if old.endswith("_cut"):assert runs[i,new][0]["model"]==runs[i,old][0]["model"]
            for key in TESTS:
                field=key.removesuffix("_pairs")
                x,y=([v[field]for v in q]for q in (left,right))
                if key.endswith("_pairs"):x,y=pair(x),pair(y)
                changes.append(delta(i,"earlier",old,new,key,x,y))
            for mode in test.MODES:
                v,w=prompts[i,old,mode],prompts[i,new,mode]
                assert v and [r["cue"]for r in v]==[r["cue"]for r in w]
                for key in ("problem","effect","facts","whole","later","strict","silent"):
                    x,y=([r[key]for r in lot]for lot in (v,w))
                    changes.append(delta(i,mode,old,new,key,x,y))
                    if mode=="withdraw":continue
                    a,b=([int(all(r[key]for r in h))for h in buckets(lot,"j").values()]for lot in (v,w))
                    changes.append(delta(i,mode,old,new,key+"_groups",a,b))
    gates=[]
    answers=buckets(tables,"seed","arm")
    choices=buckets(value["decision"],"seed","arm")
    for i in (1,2,3):
        if any((i,a)not in choices for a in (*ARMS,"slow_cut","fast_cut")):continue
        old,=[r for r in rows("summary","keystone")if r["seed"]==i and r["arm"]=="before"]
        local,req,cut,control=[choices[i,a][0]for a in (*ARMS,"slow_cut","fast_cut")]
        score=lambda z:sum(z[k]for k in ("complete_cue","complete_fresh","complete_change"))
        gain=score(req)-score(local)
        lost=score(req)-score(cut)
        better=any(req[k]>local[k]for k in ("complete_fresh","complete_change"))
        base=answers[i,"slow"][0]
        stays={k+"_change":base[k]-old[k]for k in ("chat","prior","complete")}
        clean=not any(base[k]for k in ("raw","excess","bad","goal_bad"))and base["goal_open"]==48
        retained=min(stays.values())>=-2
        panel={(r["arm"],r["group"]):r for r in value["summary"]if r["seed"]==i}
        increments=[panel["slow",k]["problem"]-panel["fast",k]["problem"]for k in ("cue","fresh")]
        stable=req["complete_change"]>=local["complete_change"]
        hit=gain>=6 and lost>=4 and better and min(increments)>=4 and stable
        gates.append(dict(seed=i,fast=score(local),fast_cut=score(control),slow=score(req),
            cut=score(cut),gain=gain,cue_gain=increments[0],fresh_gain=increments[1],stable=int(stable),loss_on_cut=lost,better=int(better),route=int(hit),**stays,
            clean=int(clean),retained=int(retained),absolute=req["passes"],
            passed=int(hit and retained and clean and req["passes"])))
    export.update(changes=changes,gates=gates)
    return export


def verify():
    inputs=[list(rows(k,STUDY))for k in ("fits","steps","writers","answers","runs","items")]
    result=total(*inputs)
    for k,v in result.items():assert list(rows(k,STUDY))==v,k
    print("FOYER",len(inputs[0]),"fits",len(inputs[1]),"updates",len(inputs[2]),"writers",len(inputs[5]),"branches")


if __name__=="__main__":verify()
