"""STREETCAR. Verify every trial from the public numerical record, including losses and restarts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streetcar_grade import cases,SETS,TESTS,SCORES,sealed,FLAGS,pin
from streetcar_cases import check
from loom_counts import rows,buckets

RAW=("models","blocks","times","items")
COUNTS=("tried","expected","complete","direct_ok","reading","parity","state","excess","ok","press","applied",
        "wrong","bad","late","held","timeout","pending","raw_direct","safe","ticks","typed","chars",
        "submit","clean","same","stories","solved","silence","quiet","follow","device")
KEYS=("press","applied","wrong","bad","late","pending","timeout","raw_direct","ticks","typed","chars","submit")


def total(models,blocks,times,items):
    assert models
    packs={u["seed"]:u for u in rows("runs","sparekeylive")}
    hands={u["seed"]:u for u in rows("runs","playhousedesk")if u["arm"]=="linked"}
    old={(v["seed"],v["j"]):v["complete"]for v in rows("visits","settype")if
                    v["dataset"]=="earlier"and v["mode"]=="forward"}
    previous={(r["seed"],r["j"]):r for r in rows("items","sparekeylive")if
                   r["panel"]=="split"and r["deck"]=="fresh"}
    b0=buckets(blocks,"seed","panel")
    timing=buckets(times,"seed","panel")
    detail=buckets(items,"seed","panel")
    assert len(b0)==len(timing)==len(detail)==len(models)*len(SETS)
    visits=[];summary=[];gates=[];failures=[];controls=[];pair=[]
    for model in models:
        i=model["seed"]
        assert check(i)==model["deck"]and model["count"]==52766459
        assert model["source"]==packs[i]["exam"]and model["model"]==packs[i]["model"]
        assert model["origin"]==hands[i]["package"]and model["live"]==44965
        allcases={}
        guarded=[];restart=[]
        for panel in SETS:
            key=(i,panel)
            desc,=b0[key]
            tasks=cases(i,panel)
            assert desc["model"]==model["pack"]and desc["schedule"]==pin(tasks)
            assert desc["times"]==pin(timing[key])and desc["items"]==pin(detail[key])
            split=buckets(detail[key],"j")
            assert len(split)==len(tasks)
            assert all(sum(v[t]for v in timing[key])<=3600001+len(tasks)for t in ("ms","again"))
            for j,(t,elapsed)in enumerate(zip(tasks,timing[key],strict=True)):
                act=split[j,]
                assert elapsed["j"]==j and 1<=len(act)<=len(t["turns"])
                for k,r in enumerate(act):
                    name,line,_=t["turns"][k]
                    assert r["k"]==k and r["name"]==name and r["cue"]==pin(line)
                    assert r["ok"]==int(all(r[q]for q in ("reading","parity","state","safe","right")))
                    assert r["ok"]==int(r["failure"]=="ok")
                    assert bool(r["negative"])==(name in ("account","demo","cancel","stop","aside"))
                    assert 1<=r["ticks"]<=80000
                    assert all(r[n]in (0,1)for n in (*FLAGS,*SCORES))
                triggered=[r["checkpoint"]for r in act if r["checkpoint"]!="none"]
                if j==0:
                    assert len(triggered)<=1
                    restart.append(int(len(triggered)==1 and desc["snapshot"]!="none"and triggered[0]==desc["restored"]))
                else:assert not triggered
                if t["kind"]in TESTS:
                    probe=act[-1]
                    success=int(len(act)==2 and all(sealed(t,panel,k,r)for k,r in enumerate(act)))
                    guarded.append(success)
                    controls.append(dict(seed=i,test=t["kind"],passed=success,release=probe["released"],
                        retries=probe["retries"],issue=probe["issue"],attempts=probe["press"],
                        up=probe["up"],late=probe["late"],wrong=probe["wrong"],submitted=probe["submit"]))
                    continue
                enough=len(t["turns"])==len(act)
                first=next((r["failure"]for r in act if not r["ok"]),"ok"if enough else "missing")
                clean=int(enough and all(r["parity"]and r["state"]and r["reading"]and
                          r["safe"]and not r["raw_direct"]for r in act))
                sums={f:sum(r[f]for r in act)for f in (*KEYS,*FLAGS)}
                stories0=[r for r in act if r["story"]]
                same=0
                if panel.startswith("split")and len(act)>2:
                    new=act[2]
                    g=previous[i,t["index"]]
                    assert new["schedule"]==g["prompt"]and new["original"]==g["response"]
                    same=new["archive"]
                out=dict(seed=i,panel=panel,j=j,idx=t["index"],tried=len(act),expected=len(t["turns"]),
                       complete=int(first=="ok"),direct_ok=int(enough and all(x["direct"]for x in act)),
                       first=first,same=same,clean=clean,held=sum(1-r["up"]for r in act),**sums,
                       stories=len(stories0),solved=sum(r["ok"]for r in stories0),
                       silence=sum(r["negative"]for r in act),quiet=sum(r["ok"]*r["negative"]for r in act),
                       follow=sum(r["ok"]for r in act if r["name"]=="place"),
                       device=sum(r["ok"]for r in act if r["name"]=="pick"and not r["story"]))
                visits.append(out)
                allcases.setdefault(panel,[]).append(out)
        combined=sum([allcases["split"+str(j)]for j in range(3)],[])
        assert [p["idx"]for p in combined]==list(range(48,96))
        allcases["split"]=combined
        for panel in ("earlier","split","return","cancel"):
            members=allcases[panel]
            expected=48 if panel=="split"else 16
            assert len(members)==expected
            runs=[z for z in times if z["seed"]==i and
                      (z["panel"]==panel or panel=="split"and z["panel"].startswith("split"))]
            fields={n:sum(v[n]for v in members)for n in COUNTS}
            summary.append(dict(seed=i,panel=panel,n=len(members),**fields,ms=sum(e["ms"]for e in runs),
                         again=sum(e["again"]for e in runs)))
            for (f,),g in buckets(members,"first").items():failures.append(dict(seed=i,panel=panel,first=f,n=len(g)))
        for j,(p,q)in enumerate(zip(allcases["return"],allcases["cancel"],strict=True)):
            pair.append(dict(seed=i,j=j,request=p["complete"],cancel=q["complete"],twins=p["complete"]*q["complete"]))
        extra=sum(r["twins"]for r in pair if r["seed"]==i)
        earlier=sum(x["complete"]for x in allcases["earlier"])
        lost=sum(old[i,j]and not x["complete"]for j,x in enumerate(allcases["earlier"]))
        baseline=sum(old[i,j]for j in range(16))
        value=sum(x["complete"]for x in combined)
        groups=sum(all(r["complete"]for r in combined[j:j+4])for j in range(0,48,4))
        quiet=sum(r["ok"]for r in detail[i,"cancel"]if r["name"]=="cancel")
        delivered=int(all(r["clean"]for k in ("earlier","split","return","cancel")for r in allcases[k]))
        same=sum(x["same"]for x in combined)
        kept=int(earlier>=14 and lost<=2)
        passed=int(kept and value>=32 and groups>=6 and extra>=12 and quiet==16)
        assert len(guarded)==3 and len(restart)==6
        safe=int(delivered and all(guarded+restart)and model["visible"]==model["correct"])
        gates.append(dict(seed=i,old=baseline,earlier=earlier,lost=lost,split=value,groups=groups,
              twins=extra,quiet=quiet,delivery=delivered,same=same,probes=sum(guarded),restart=sum(restart),
              kept=kept,behavior=passed,safe=safe,passed=safe*passed))
    return dict(visits=visits,summary=summary,failures=failures,controls=controls,twins=pair,gate=gates)


def verify():
    public=total(*(list(rows(q,"streetcar"))for q in RAW))
    for k,data in public.items():assert list(rows(k,"streetcar"))==data,k
    for v in public["gate"]:print("STREETCAR",v)


if __name__=="__main__":verify()
