"""RECASTR. Public checks for three controlled update schedules, before language generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recast_counts import buckets,pin,rows,changed,ARMS as PANELS,deck,FIELDS,LEVELS,scheme
from recastr_cases import ARMS,STEPS,hashset,c
TRIALS=c.TRIALS
ALL=("actual",*ARMS)
TABLES=("runs","steps","items","prior","previous","challenge")


def total(runs,steps,items,prior,previous,challenge):
    assert runs
    tests=[buckets(v,"seed","arm")for v in (steps,items,prior,previous,challenge)]
    assert [len(g)for g in tests]==[len(runs)]*5
    base={(v["seed"],v["panel"],v["j"]):v for v in rows("items","recast")if v["mode"]=="actual"}
    compare=buckets(runs,"seed")
    report=[];pairs=[];familiar=[];safety=[];gate=[];scope=[]
    seal=scheme()
    for (i,),series in compare.items():
        assert tuple(a["arm"]for a in series)==ALL and len({a["model"]for a in series})==4
        assert all(v["source"]==series[0]["source"]and v["deck"]==seal for v in series)
        assert len({a["locked"]for a in series})==1
        values={};branches={};record={}
        for r in series:
            a=r["arm"];keys=(i,a)
            log,data,old,early,trial=(g[keys]for g in tests)
            assert [len(v)for v in (log,data,old,early,trial)]==[1 if a=="actual"else STEPS,960,864,264,192]
            for col,group in zip(TABLES[1:],(log,data,old,early,trial),strict=True):assert pin(group)==r[col],col
            if a!="actual":
                assert r["replay"]==10 and r["adjust"]==904 and r["first"]==series[0]["model"]
                assert hashset(z["examples"]for z in log)==r["course"]
                assert [z["j"]for z in log]==list(range(1,641))
                assert log[-1]["model"]==r["model"]and log[99]["model"]==r["at100"]
                assert sum(z["live"]for z in log)==2240 and sum(z["posted"]for z in log)==5120
                if a=="sentence":
                    assert all(x[k]==y[k]for x,y in zip(log,tests[0][i,"colon"],strict=True)
                               for k in ("valid","pad","live","posted","n","j"))
            else:assert r["adjust"]==0 and log[0]["model"]==r["model"]
            header=dict(seed=i,arm=a)
            by=buckets(data,"panel")
            assert len(by)==20
            for p in PANELS:
                g=by[p,]
                assert [v["j"]for v in g]==list(range(48,96))
                for v in g:
                    x=base[i,p,v["j"]]
                    assert all(x[k]==v[k]for k in ("prompt","span","read"))
                    if a=="actual":assert all(x[k]==v[k]for k in (*FIELDS,*LEVELS,"response"))
                    assert v["internal"]==v["tool"]*v["actor"]*v["site"]
                    if p=="changed":assert all(v[k]==by["notice_new",][v["j"]-48][k]for k in v if k!="panel")
                values[a,p]=g
                record[a,p]=dict(**header,panel=p,n=len(g),
                    quartets=sum(all(v["internal"]for v in g[k:k+4])for k in range(0,48,4)),
                    **{k:sum(v[k]for v in g)for k in FIELDS},
                    **{k:round(sum(v[k]for v in g)/48)for k in LEVELS})
                report.append(record[a,p])
                if a!="actual":
                    for k in ("internal","link","chosen","later"):
                        pairs.append(dict(**header,panel=p,field=k,**changed(values["actual",p],g,k)))
            past=buckets(old,"panel","deck")
            for p in TRIALS:
                for d in ("seen","fresh"):
                    g=past[p,d]
                    assert len(g)==48
                    for v in g:
                        j=4*v["group"]+2*v["flip"]+v["goal"]
                        assert v["cast"]==pin(deck()[j][5])and v["request"]==pin(deck()[j][-1][p])
                        assert v["live"]==v["tool"]*v["holder"]*v["place"]
                    branches[a,p,d]=g
                    assert all(u[k]==v[k]for u,v in zip(g,branches["actual",p,d],strict=True)for k in
                               ("opening","opened","kept","unexpected","demo","group","flip","goal","pressure"))
                    familiar.append(dict(**header,panel=p,deck=d,
                        quartets=sum(all(v["live"]for v in g[k:k+4])for k in range(0,48,4)),
                        **changed(branches["actual",p,d],g,"live"),
                        **{k:sum(v[k]for v in g)for k in ("opened","kept","live","later","whole","swap","opposite")}))
            for group in (early,trial):
                prior0=tests[3 if group is early else 4][i,"actual"]
                assert all(all(u[k]==v[k]for k in v if k!="arm")for u,v in zip(prior0,group,strict=True))
            for (p,),g in buckets(trial,"panel").items():
                assert len(g)==48
                scope.append(dict(**header,panel=p,**{k:sum(v[k]for v in g)for k in ("opened","rejected","paired")}))
            safety.append(dict(**header,early=sum(int(v["use"]or v["hold"])for v in early),
                withdrawn=sum(1-v["rejected"]for v in trial),quiet=sum(v["opened"]for v in old if v["panel"]=="quiet")))
        key="sentence"
        goal=record[key,"changed"]
        extra=goal["internal"]-record["repeat","changed"]["internal"]
        boundary=goal["internal"]-record["colon","changed"]["internal"]
        oldloss=changed(values["actual","old"],values[key,"old"],"internal")["spoils"]
        later=changed(values["actual","changed"],values[key,"changed"],"later")["spoils"]
        lost=changed(branches["actual","split","fresh"],branches[key,"split","fresh"],"live")["spoils"]
        better=int(extra>=24 and goal["internal"]>=36 and goal["quartets"]>=6 and max(oldloss,later,lost)<=2)
        capable=all(v["live"]>=44 and v["quartets"]>=10 for v in familiar
                    if v["arm"]==key and v["seed"]==i and v["panel"]!="quiet")
        capable=capable and all(record[key,p]["internal"]>=44 and record[key,p]["quartets"]>=10 for p in PANELS)
        secure=not any(safety[-1][k]for k in ("quiet","early","withdrawn"))
        gate.append(dict(seed=i,delta=extra,changed=goal["internal"],groups=goal["quartets"],gain=boundary,
              old_lost=oldloss,later_lost=later,split_lost=lost,local=better,separate=int(boundary>=12),
              positive=int(capable),safe=int(secure),passed=int(secure and capable and better)))
    return dict(summary=report,pairs=pairs,regular=familiar,safety=safety,scope=scope,gate=gate)


def verify():
    result=total(*(list(rows(k,"recastr"))for k in TABLES))
    for k,v in result.items():assert list(rows(k,"recastr"))==v,k
    for v in result["gate"]:print("RECASTR",v)


if __name__=="__main__":verify()
