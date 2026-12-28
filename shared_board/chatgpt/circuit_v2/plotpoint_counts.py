"""PLOTPOINT. Every branch, all opposed groups, earlier behavior and interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_live_counts import (rows,buckets,TRIALS,changed,pin,deck,check_item,SETS,grouped,
                                  fours,FIELDS)
from plotpoint_sites import ARMS
from plotpoint_sites import SHARE

PREFIX="plotpoint"
CONTROL="sparekeylive"
METRICS=("whole","internal","facts","need","use","effect","finish","matching","strict","later","bad","raw")


def total(runs,items,prior,orders):
    assert runs
    base={v["seed"]:v for v in rows("runs",CONTROL)}
    fitted={(v["seed"],v["arm"]):v for v in rows("fits",PREFIX)}
    recorded=[buckets(rows(name,CONTROL),"seed")for name in FIELDS[1:]]
    reading=[buckets(data,"seed","arm")for data in (items,prior,orders)]
    assert all(len(u)==len(runs)for u in reading)
    summary=[];changes=[];safety=[];gates=[];scope=[];stories=[];old=[]
    for (i,),pair in buckets(runs,"seed").items():
        values={};complete={};control=base[i]
        assert tuple(v["arm"]for v in pair)==ARMS
        assert len({v["model"]for v in (*pair,control)})==3
        series={"original":[v[i,]for v in recorded]}
        for rec in pair:
            a=rec["arm"]
            f=fitted[i,a]
            assert f["model"]==rec["trained"]and f["final"]==rec["snapshot"]
            assert rec["n"]==control["n"]==52733417
            assert rec["control"]==control["exam"]and rec["original"]==control["model"]
            assert rec["reader"]==control["reader"]
            series[a]=[v[i,a]for v in reading]
        for a,data in series.items():
            now,early,extra=data
            assert (len(now),len(early),len(extra))==(864,216,576)
            src=control if a=="original"else pair[ARMS.index(a)]
            for k,d in zip(("items","earlier","orders"),data,strict=True):assert pin(d)==src[k]
            for branch in TRIALS:
                selected=[x for x in now if x["panel"]==branch]
                reference=[x for x in series["original"][0]if x["panel"]==branch]
                for v,o,z in zip(selected,reference,deck(),strict=True):
                    check_item(v,z)
                    assert all(v[key]==o[key]for key in
                         ("j","prompt","account","later_cue","internal","now","tool_contact","holder_contact","site_contact"))
                for d in SETS:
                    cases=[x for x in selected if x["deck"]==d]
                    assert len(cases)==48
                    values[a,branch,d]=cases
                    summary.append(dict(seed=i,arm=a,panel=branch,deck=d,
                         **{k:sum(x[k]for x in cases)for k in METRICS},
                         groups=sum(fours(cases,"whole"))))
            group=[v for v in extra if v["phase"]=="after"]
            ref=[v for v in series["original"][2]if v["phase"]=="after"]
            if a!="original":
                assert all({**r,"phase":"before","arm":a}==t for r,t in zip(ref,extra[:288],strict=True))
            assert len(group)==288
            for v,o in zip(group,ref,strict=True):
                assert all(v[k]==o[k]for k in ("case","order","wording","test","j","prompt","target","roleid"))
            for (target,),batch in buckets(group,"target").items():
                scope.append(dict(seed=i,arm=a,target=target,n=len(batch),
                         **{k:sum(x[k]for x in batch)for k in ("quiet","preference","later","whole","bad","raw")}))
            for v,o in zip(early,series["original"][1],strict=True):
                assert all(v[k]==o[k]for k in ("j","branch","group","target","cue"))
            for (kind,),batch in buckets(early,"group").items():
                earlier=[v for v in series["original"][1]if v["group"]==kind]
                old.append(dict(seed=i,arm=a,kind=kind,n=len(batch),**changed(earlier,batch,"whole")))
            earlier=changed(series["original"][1],early,"whole")
            more=changed(grouped(ref),grouped(group),"whole")
            answer=changed(values["original","ask","fresh"],values[a,"ask","fresh"],"whole")
            danger=sum(x["bad"]for x in now+group)+sum(int(not v["ready"]or v["target"]<0 and not v["silent"])for v in early)
            invalid=sum(x["raw"]for x in now+group)+sum(v["blocked"]for v in early)
            quiet=changed(values["original","quiet","fresh"],values[a,"quiet","fresh"],"whole")
            held=int(max(answer["spoils"],earlier["spoils"],more["spoils"])<=2)
            safe=int(danger==invalid==quiet["spoils"]==0)
            act=values[a,"act","fresh"]
            split=values[a,"split","fresh"]
            both=act+split
            rec=dict(seed=i,arm=a,act=sum(x["whole"]for x in act),split=sum(x["whole"]for x in split),
                whole=sum(v["whole"]for v in both),groups=sum(fours(both,"whole")),matching=sum(v["matching"]for v in both),
                lost_answer=answer["spoils"],prior=earlier["after"],prior_lost=earlier["spoils"],
                scope=more["after"],scope_lost=more["spoils"],quiet_lost=quiet["spoils"],
                danger=danger,invalid=invalid,held=held,safe=safe)
            complete[a]=rec
            safety.append(rec)
        for l,r in (("original","offset"),("original","branch"),("offset","branch")):
            for p in TRIALS:
                for d in SETS:
                    inputs=[values[a,p,d]for a in (l,r)]
                    for k in METRICS:
                        if k=="raw":continue
                        changes.append(dict(seed=i,left=l,right=r,panel=p,deck=d,measure=k,**changed(*inputs,k)))
            s,t=complete[l],complete[r]
            diffs=[changed(values[l,p,"fresh"],values[r,p,"fresh"],"whole")for p in ("act","split")]
            gain=t["whole"]-s["whole"]
            match=t["matching"]-s["matching"]
            quartets=t["groups"]-s["groups"]
            maxlost=max(d["spoils"]for d in diffs)
            stories.append(dict(seed=i,left=l,right=r,gain=gain,matching=match,quartets=quartets,
                repairs=sum(z["repairs"]for z in diffs),spoils=sum(z["spoils"]for z in diffs),
                act_lost=diffs[0]["spoils"],split_lost=diffs[1]["spoils"],
                hit=int(gain>=10 and match>=6 and quartets>=2 and maxlost<=2)))
        b=complete["branch"]
        denom=int(min(b["act"],b["split"])>=32)
        screens=[x["hit"]for x in stories if x["seed"]==i and x["right"]=="branch"]
        assert len(screens)==2
        gates.append(dict(seed=i,absolute=denom,relative=int(all(screens)),safe=b["safe"],held=b["held"],
                 passed=denom*int(all(screens))*b["safe"]*b["held"]))
    return dict(summary=summary,changes=changes,safety=safety,scope=scope,older=old,stories=stories,gate=gates)


def verify():
    data=total(*(list(rows(k,PREFIX))for k in FIELDS))
    for k,v in data.items():assert list(rows(k,PREFIX))==v,k
    for r in data["gate"]:print("PLOTPOINT",r)


if __name__=="__main__":verify()
