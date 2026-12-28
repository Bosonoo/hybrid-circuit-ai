"""RECAST. Paired reconstruction of a frozen word-distance test without trained weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recast_cases import ARMS,HEAD,deck,pin,prompt,key,verify as scheme
from switchplate_counts import rows,buckets,changed

MODES=("actual","before","after")
FIELDS=("chosen","link","both","skip","top","read","raw","tool","actor","site","internal","wrong","later")
LEVELS=("focused","attached","pressure")
TRIALS=("old","changed","after_classic","front_classic","after_new","front_new")


def total(runs,data,coeff):
    assert runs
    fixed=scheme()
    start={(v["seed"],v["arm"]):v for v in rows("runs","sparekeyr")}
    commands={(v["seed"],v["arm"]):v for v in rows("runs","ballotboxr")}
    subjects=buckets(data,"seed")
    copies=buckets(coeff,"seed")
    assert len(subjects)==len(copies)==len(runs)
    report=[];tests=[];diff=[];gates=[]
    for hdr in runs:
        i=hdr["seed"]
        main=subjects[i,];scales=copies[i,]
        assert hdr["deck"]==fixed and pin(main)==hdr["items"]and pin(scales)==hdr["weights"]
        assert hdr["reader"]==start[i,"last_apart"]["model"]and hdr["guide"]==commands[i,"guide"]["model"]
        assert len(scales)==13
        for n,t in enumerate(scales,-6):
            assert t["distance"]==n
            for variant,direction in (("before",-1),("after",1)):
                if n*direction>=4:
                    avg=sum(scales[6+w*direction]["actual"]for w in (2,3))*.5
                    assert abs(avg-t[variant])<=2
                else:assert t[variant]==t["actual"]
        samples=buckets(main,"mode","panel")
        assert len(samples)==len(MODES)*len(ARMS)
        checks=[]
        for mode in MODES:
            for a in ARMS:
                g=samples[mode,a]
                assert [v["j"]for v in g]==list(range(48,96))
                for v in g:
                    subj=deck()[v["j"]]
                    assert v["prompt"]==pin(prompt(subj,a))and v["span"]==key(subj,a)[3]
                    assert all(v[k]in (0,1)for k in FIELDS)
                    assert all(0<=v[k]<=1000001 for k in ("focused","attached"))
                    assert v["internal"]==v["tool"]*v["actor"]*v["site"]
                    if a=="changed":
                        b=samples[mode,"notice_new"][v["j"]-48]
                        assert all(v[k]==b[k]for k in v if k!="panel")
                summary=dict(seed=i,mode=mode,panel=a,
                    quartets=sum(all(v["internal"]for v in g[j:j+4])for j in range(0,48,4)),
                    **{k:sum(int(v[k])for v in g)for k in FIELDS},
                    **{k:round(sum(v[k]for v in g)/len(g)) for k in LEVELS})
                report.append(summary)
                if mode!="actual":
                    for k in ("internal","link","chosen","later"):
                        diff.append(dict(seed=i,mode=mode,panel=a,field=k,**changed(samples["actual",a],g,k)))
            for lead in HEAD:
                rec=changed(samples[mode,"after_"+lead],samples[mode,"front_"+lead],"internal")
                tests.append(dict(seed=i,mode=mode,lead=lead,**rec))
                if mode=="actual":checks.append(rec["after"]-rec["before"])
        def movement(p,field="internal"):return changed(samples["actual",p],samples["before",p],field)
        case=movement("changed")
        raw=case["before"]
        altered=case["after"]
        delta=altered-raw
        lead=altered-sum(v["internal"]for v in samples["after","changed"])
        early=movement("old")["spoils"]
        later=sum(movement(p,"later")["spoils"]for p in ARMS)
        gates.append(dict(seed=i,classic=checks[0],new=checks[1],position=int(min(checks)>=12),
                          raw=raw,altered=altered,delta=delta,lead=lead,old_lost=early,later_lost=later,
                          sufficient=int(delta>=24 and altered>=36 and lead>=16 and early<=2 and later<=2)))
    return dict(summary=report,pairs=tests,changes=diff,gate=gates)


def compare(data):
    # Optional agreement with a separate writer rollout. Do not quietly erase discrepancies.
    ref={(v["seed"],v["arm"],v["j"]):v for v in rows("items","phrasing")}
    check=[]
    selected={"old":"0000go","changed":"1000go"}
    for x in data:
        if x["mode"]!="actual"or x["panel"]not in selected:continue
        i,j=x["seed"],x["j"]
        target=selected[x["panel"]]
        if (i,target,j)not in ref:continue
        r=ref[i,target,j]
        assert x["prompt"]==pin(prompt(deck()[j],x["panel"]))
        assert r["prompt"]==pin((prompt(deck()[j],x["panel"]),))
        check.append(dict(seed=i,panel=x["panel"],j=j,independent=x["internal"],full=r["internal"],
            differs=int(x["internal"]!=r["internal"]),read_change=int(x["read"]!=r["read"])))
    return check


def verify():
    data=list(rows("items","recast"))
    counts=total(list(rows("runs","recast")),data,list(rows("coeff","recast")))
    for k,v in counts.items():assert list(rows(k,"recast"))==v
    for v in counts["gate"]:print("RECAST",v)
    both=compare(data)
    print("PHRASING cross-check",len(both),sum(v["differs"]for v in both),sum(v["read_change"]for v in both))


if __name__=="__main__":verify()
