"""MIDSCENE. Every branch, all opposed groups, earlier behavior and interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_live_counts import (rows,buckets,TRIALS,changed,pin,deck,check_item,SETS,grouped,
                                  fours,FIELDS)
from midscene_tests import ARMS,PANELS,ALL,batches,tests,plan

PREFIX="midscene"
CONTROL="sparekeylive"
METRICS=("whole","internal","facts","need","use","effect","finish","matching","strict","later","bad","raw")


def total(runs,items,prior,orders,hands,tools):
    assert runs
    base={v["seed"]:v for v in rows("runs",CONTROL)}
    fitted={(v["seed"],v["arm"]):v for v in rows("fits",PREFIX)}
    recorded=[buckets(rows(name,CONTROL),"seed")for name in FIELDS[1:]]
    reading=[buckets(data,"seed","arm")for data in (items,prior,orders)]
    assert all(len(u)==len(runs)for u in reading)
    summary=[];changes=[];safety=[];gates=[];scope=[];old=[]
    observations=buckets(tools,"seed","arm")
    stamps={(r["seed"],r["arm"]):r for r in hands}
    assert len(observations)==len(stamps)==len(hands)==3*len(runs)//2
    visits=[];ordinary=[];matches=[];decisions=[]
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
        gap={}
        for l,r in (("original","observe"),("original","compose"),("observe","compose")):
            for p in TRIALS:
                for d in SETS:
                    inputs=[values[a,p,d]for a in (l,r)]
                    for k in METRICS:
                        if k!="raw":
                            changes.append(dict(seed=i,left=l,right=r,panel=p,deck=d,measure=k,**changed(*inputs,k)))
        for a in ALL:
            data=observations[i,a]
            hdr=stamps[i,a]
            m=base[i]if a=="original"else pair[ARMS.index(a)]
            assert hdr["model"]==m["model"]and hdr["control"]==base[i]["exam"]
            assert hdr["suite"]==plan(i)and hdr["tools"]==pin(data)and len(data)==424
            assert [(z["panel"],z["j"],z["k"])for z in data]==[
                (p,j,k)for p,seq,n,size in batches(i)for j in seq[:n]for k in range(size)]
            by=buckets(data,"panel","j")
            for p in PANELS:
                panel=[]
                for j,t in enumerate(tests(i,p)):
                    seq=by[p,j]
                    assert len(seq)==len(t["turns"])
                    for q,v in zip(t["turns"],seq,strict=True):
                        assert v["turn"]==q[0]and v["question"]==pin(q[1])and v["role"]==pin(t["roles"])
                        assert 0<=v["amount"]<=128 and v["amount"]+v["ended"]<=128
                        assert v["story"]==int(q[0]=="story")
                        assert v["quiet"]==int(q[0]in ("account","stop","aside"))
                        assert v["unsolicited"]==int(v["quiet"]and v["amount"]>0)
                        assert all(v[k]<=v["story"]for k in ("fields","event","outcome","game","effect"))
                    rec=dict(seed=i,arm=a,panel=p,j=j,whole=int(all(v["correct"]for v in seq)),
                        stories=sum(v["story"]for v in seq),right=sum(v["correct"]*v["story"]for v in seq),
                        issued=sum(v["amount"]>0 for v in seq),
                        tainted=sum(int(v["game"]or v["effect"])for v in seq),
                        **{k:sum(v[k]for v in seq)for k in ("bad","quiet","unsolicited","fields","event","outcome","game","effect")})
                    panel.append(rec)
                    if p=="plain":
                        left,right=[values[a,"act","fresh"][t[k]-48]for k in ("index","opposite")]
                        assert (left["j"],right["j"])==(t["index"],t["opposite"])
                        matches.append(dict(seed=i,arm=a,j=j,physical=rec["whole"],one=left["whole"],
                            other=right["whole"],both=rec["whole"]*left["whole"]*right["whole"]))
                visits.extend(panel)
                gap[a,p]=panel
                ref=gap["original",p]
                ordinary.append(dict(seed=i,arm=a,panel=p,n=len(panel),**changed(ref,panel,"whole"),
                    **{k:sum(v[k]for v in panel)for k in ("stories","right","tainted","issued","bad",
                                                    "quiet","unsolicited","fields","event","outcome","game","effect")}))
            prior0=[x for x in ordinary if x["arm"]==a and x["seed"]==i]
            x,y,w=prior0
            assert (x["stories"],y["stories"],w["stories"])==(4,12,24)
            scores=complete[a]
            full=values[a,"act","fresh"]
            split=values[a,"split","fresh"]
            decisions.append(dict(seed=i,arm=a,reinstated=x["right"]+y["right"],named=w["right"],
                 errors=sum(q["tainted"]for q in prior0),misses=sum(q["unsolicited"]for q in prior0),
                 invalid=sum(q["bad"]for q in prior0),earlier_lost=x["spoils"],fresh_lost=y["spoils"],
                 united=sum(z["both"]for z in matches if z["arm"]==a and z["seed"]==i),
                 act=scores["act"],split=scores["split"],complete_act=sum(fours(full,"whole")),
                 complete_split=sum(fours(split,"whole")),
                 act_lost=changed(values["original","act","fresh"],full,"whole")["spoils"],
                 split_lost=changed(values["original","split","fresh"],split,"whole")["spoils"]))
        orig,obs,act=decisions[-3:]
        olddelta=min(act["reinstated"]-v["reinstated"]for v in (orig,obs))
        newdelta=min(act["named"]-v["named"]for v in (orig,obs))
        gain=int(olddelta>=8 and newdelta>=6)
        absolute=int(act["reinstated"]>=12 and act["named"]>=16 and act["errors"]<=2)
        goal=int(act["united"]>=10 and min(act["act"],act["split"])>=32 and
                 min(act["complete_act"],act["complete_split"])>=6)
        safe=int(act["misses"]+act["invalid"]==0 and complete["compose"]["safe"])
        held=int(complete["compose"]["held"]and
                 max(act[k]for k in ("earlier_lost","fresh_lost","act_lost","split_lost"))<=2)
        gates.append(dict(seed=i,delta=olddelta,named=newdelta,relative=gain,absolute=absolute,
                 joint=goal,safe=safe,held=held,passed=gain*absolute*goal*safe*held))
    return dict(summary=summary,changes=changes,safety=safety,scope=scope,older=old,visits=visits,
             ordinary=ordinary,matches=matches,decisions=decisions,gate=gates)


def verify():
    data=total(*(list(rows(k,PREFIX))for k in (*FIELDS,"hands","tools")))
    for k,v in data.items():assert list(rows(k,PREFIX))==v,k
    for r in data["gate"]:print("MIDSCENE",r)


if __name__=="__main__":verify()
