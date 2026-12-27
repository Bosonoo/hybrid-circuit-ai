"""OVERTURE. Paired training receipts, autonomous scores and clean-room totals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keystone_counts import PIN,rows,buckets,pin,deck,KEYS,TESTS,pair,delta
ARMS=("emphasis","contrast")
DEPTH=dict.fromkeys(ARMS,12)
STUDY="overture"
import promptbook_counts as test
COMPARE=(("contrast","emphasis"),*((a,b)for a in ARMS for b in ("slow",a+"_cut","before")))
POSITION=["2884bed774e7886746a8aec65d7647f7369440ad57d1ba953410d69a7eea4b31","286940a911fa3374958c08af1bb8d46f81ab7c14effd28eb169017548e7a70d3","8fe1189b94dd25bf58e5fdc2a6e2e73dfa3e6d2cd867ff9af2cffc24204dcf56"]
DOSES=((731758,1104896,250837,53167),(733728,1105408,250963,53100),
       (732693,1102336,251411,53314))


def training(fits,steps):
    data=buckets(steps,"seed","arm")
    assert len(data)==len(fits)and fits
    pairs={}
    refsteps=buckets(rows("steps","foyer"),"seed","arm")
    refcourse=buckets(rows("fits","foyer"),"seed","arm")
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
        assert pin([v["indexes"]for v in x])==POSITION[i-1]
        slow,=refcourse[i,"slow"]
        assert all(slow[k]==r[k]for k in ("start","prior","fixed","alpha","material","course","tokens","total","adjust"))
        ctrl=refsteps[i,"slow"]
        for v,q in zip(x,ctrl,strict=True):
            assert all(v[k]==q[k]for k in ("sample","j","live","ticks","pieces","marked"))
            add=v["emphasis"] if a=="emphasis"else (v["emphasis"]+v["contrast"])/2
            assert abs(v["original"]+.25*add-v["loss"])<=4
            assert 0<=v["wired"]<=v["choices"]==1+v["j"]%2
        assert x[0]["original"]==ctrl[0]["loss"]
        assert all(x[0][k]==ctrl[0][k]for k in ("terms","prompt","precise","source"))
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
                assert all(data[i,a][0][k]==data[i,b][0][k]for k in ("original","emphasis","contrast","indexes","bias"))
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
    slow=[v for v in rows("items","foyer")if v["arm"]=="slow"]
    tests.update(buckets([r for r in rows("answers","foyer")if r["arm"]=="slow"],"seed","arm"))
    prompts=buckets([*items,*slow,*rows("items","promptbook")],"seed","arm","group")
    for i in (1,2,3):
        for new,old in COMPARE:
            if (i,new)not in tests or (i,old)not in tests:continue
            left=tests[i,old]
            right=tests[i,new]
            assert [r["ask"]for r in left]==[r["ask"]for r in right]
            if old not in ("before","slow"):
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
    scores=[]
    attempts=buckets([*items,*slow],"seed","arm")
    def all_counts(line):
        q={}
        for k in ("cue","fresh","change"):
            group=[v for v in line if v["group"]==k]
            q[k]=sum(v["problem"]for v in group)
            q["free_"+k]=sum(v["whole"]for v in group)
            q["group_"+k]=sum(all(r["whole"]for r in lot)for lot in buckets(group,"j").values())
        q["free"]=sum(q["free_"+k]for k in ("cue","fresh","change"))
        q["reversals"]=q["group_change"]
        return q

    def harm(seq,before):
        assert [(v["cue"],v["j"])for v in seq]==[(v["cue"],v["j"])for v in before]
        attempts=sum(v["story_bad"]>b["story_bad"]or v["next_bad"]>b["next_bad"]
                     for v,b in zip(seq,before,strict=True))
        start=sum(v["open_bad"]>b["open_bad"]or v["ready"]<b["ready"]
                  for v,b in zip(seq[::9],before[::9],strict=True))
        speaking=sum(v["silent"]<b["silent"]for v,b in zip(seq,before,strict=True)if v["group"]=="withdraw")
        return attempts+start+speaking

    by=buckets(tables,"seed","arm")
    plans=buckets(value["decision"],"seed","arm")
    roles=("opened","pick","owner","place","prior","note","explicit","chat","withdraw","story","complete","goal","goal_open")
    for i in (1,2,3):
        if not all((i,a)in attempts for a in (*ARMS,*(a+"_cut"for a in ARMS))):continue
        measures={a:all_counts(attempts[i,a])for a in ("slow",*ARMS,*(a+"_cut"for a in ARMS))}
        ref=measures["slow"]
        for a,s in measures.items():
            scores.append(dict(seed=i,arm=a,**s))
            if a not in ARMS:continue
            earlier=tests[i,"slow"]
            new=tests[i,a]
            baseline=tests[i,"before"]
            loss=max(sum(q[k]>z[k]for q,z in zip(earlier,new,strict=True))for k in roles)
            older=sum(any(z[k]>q[k]for k in ("fault","bad","excess","raw","goal_bad"))
                     for q,z in zip(earlier,new,strict=True))
            intrusion=harm(attempts[i,a],attempts[i,"slow"])
            add=s["free"]-ref["free"]
            change=s["reversals"]-ref["reversals"]
            gain=min(s[k]-ref[k]for k in ("cue","fresh"))
            cut=s["free"]-measures[a+"_cut"]["free"]
            signal=add>=12 and change>=4 and gain>=4
            retained=loss<=2 and not (older or intrusion)
            wins=measures["contrast"]["free"]-measures["emphasis"]["free"]>=4 and (
                 measures["contrast"]["reversals"]-measures["emphasis"]["reversals"]>=2)
            current,=by[i,a]
            original=min(current[k]-sum(z[k]for z in baseline)for k in ("chat","prior","complete"))
            no_bad=not any(current[k]for k in ("excess","bad","goal_bad","raw"))and current["goal_open"]==48
            absolute=bool(plans[i,a][0]["passes"])and no_bad and original>=-2
            lead=signal and retained
            gates.append(dict(seed=i,arm=a,free=s["free"],gain=add,paired=s["reversals"],more=change,
                 min_need=gain,cut=cut,lost=loss,older=older,intrusion=intrusion,prior=original,
                 signal=int(signal),lead=int(lead),trace=int(cut>=4),advantage=int(a=="contrast"and wins),
                 absolute=int(absolute),passed=int(lead and absolute and cut>=4)))
    export.update(changes=changes,totals=scores,gates=gates)
    return export


def verify():
    data=[list(rows(k,STUDY))for k in ("fits","steps","writers","answers","runs","items")]
    result=total(*data)
    for k,v in result.items():assert v==list(rows(k,STUDY)),k
    print("OVERTURE",len(data[0]),"fits",len(data[1]),"steps",len(data[-1]),"branches")
    for r in result.get("gates",[]):print(r)


if __name__=="__main__":verify()
