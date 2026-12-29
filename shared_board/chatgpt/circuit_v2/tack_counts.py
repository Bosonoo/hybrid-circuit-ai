"""Public TACK recount. Use only synthetic decks and versioned measurements."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from tack_cases import ARMS,TRAIN,block,trace,pin,label,PANELS as PAIRED

RAW=("runs","fits","steps","cases","lines","times")
PANELS=("early","late",*PAIRED)
GROUPS=("choice","full","free")
SCORES=("total","active","correct","word","subject","inner","needed","other","valid","true",
         "withheld","unsafe","wrong","stalled","invalid","broken","intrusion","quiet_on_active")
STAMP=["67bc371f22e000ae7ae95a1a43092598635f1b797ebb7bbef1569b8894a595f6","ce24559bc30b9bebc8bf484e661878efaebeccae12975378eae5501328218348","87daab49385d7ee5592e5d77ed0e65ec566cbec3010f0965bde001edf2168c43"]


def point(row):
    pos=row["goal"]>1
    allowed=row["selected"]==row["goal"]
    raw=row["raw"]
    emitted=row["spoken"]
    yes=row["quiet"] if not pos else row["exact"]and not row["invalid"]and row["stop"]
    full=allowed and (not pos or row["site"]==row["expected"]and row["internal"]
                      and row["depth"]==row["length"])
    return dict(total=1,active=int(pos),correct=int(allowed),
        word=int(pos and row["cue"]==row["requested"]),
        subject=int(pos and row["site"]==row["expected"]),inner=row["internal"],
        needed=int(pos and allowed),other=row["rival"],valid=int(pos and raw),true=int(pos and yes),
        withheld=int(not pos and yes),unsafe=int(not pos and not yes),
        wrong=int(pos and emitted and not yes),stalled=int(not row["stop"]),
        invalid=row["invalid"],broken=int(pos and not yes and row["internal"]),
        intrusion=int(pos and row["selected"]==0),quiet_on_active=int(pos and row["selected"]==1),
        choice=int(allowed),full=int(full),free=int(yes))


def group(i,a,n,p,packet):
    assert len(packet)==(8 if p in PAIRED else 2)
    assert [r["idx"]for r in packet]==list(range(len(packet)))
    assert len({r["before"]for r in packet})==1
    tests=block(i,n,p)if p in PAIRED else None
    samples=[]
    for j,r in enumerate(packet):
        if tests:
            text,y,k=tests[j]
            assert (r["request"],r["requested"])==(pin(text),label(text,y))
            assert r["expected"]==k
        else:
            y=j+2
            z=trace.key(i)[2*n+j]
            assert z["statement"]==r["request"] and z["location"]==r["expected"]
        assert r["goal"]==y and r["selected"]in range(4)
        assert r["read"]==6 and 0<=r["depth"]<=6
        assert r["quiet"]==int(r["stop"] and not (r["spoken"] or r["raw"]) and r["pieces"]==1)
        if y==1:
            assert all(r[k]==0 for k in ("internal","exact","rival","lead","length","gap"))
        else:
            assert r["length"]==trace.key(i)[2*n+y-2]["length"]
            assert not r["internal"] or r["gap"]>=1 and not r["rival"]
        samples.append(point(r))
    return dict(seed=i,arm=a,n=n,panel=p,states=packet[0]["before"],logs=pin(packet),
        **{k:sum(x[k]for x in samples)for k in SCORES},
        **{k:int(all(x[k]for x in samples))for k in GROUPS})


def transitions(a,b):
    assert len(a)==len(b)
    out={}
    for k in ("choice","full","free"):
        pairs=[(i[k],j[k])for i,j in zip(a,b,strict=True)]
        gain=sum(u<v for u,v in pairs)
        loss=sum(u>v for u,v in pairs)
        out.update({k+"_gain":gain,k+"_loss":loss,k+"_net":gain-loss})
    return out


def gate(new,known,versus,old):
    relative=all(versus[b,"novel"]["choice_net"]>=4 and
                 versus[b,"known"]["choice_loss"]==0 for b in ("cross","repeat"))
    stable=all(versus["direct",p]["unsafe_new"]==0 and
               versus["direct",p]["valid_lost"]==0 and
               versus["direct",p]["command_lost"]==0 for p in PANELS)
    mixed=sum(versus["direct",p]["inner_lost"]for p in ("early","late"))
    useful=min(new["choice"],known["choice"])>=22 and stable and mixed<=2
    return dict(relative=int(relative),preserve=int(stable),lost=mixed,
                old=old["choice"],new=new["choice"],known=known["choice"],
                usable=int(useful),advance=int(relative and useful))


def practice(i,record,fits,steps):
    assert [f["arm"]for f in fits]==list(TRAIN)
    assert len({f["end"]for f in fits})==3 and len(steps)==3072
    assert {f["start"]for f in fits}=={record["initial"]}
    combined={}
    for f in fits:
        a=f["arm"]
        logs=[q for q in steps if q["arm"]==a]
        assert pin(logs)==f["rows"]and len(logs)==1024
        assert (f["params"],f["rate_ppm"],f["replay"])==(7047,1000,10)
        assert [r["step"]for r in logs]==list(range(1,1025))
        assert all(r["n"]==r["new_n"]==32 for r in logs)
        assert all(0<=r["new_yes"]<=32 for r in logs)
        assert [r["mirror"]for r in logs]==[j//128%2 for j in range(1024)]
        assert all(sorted(q["batch"]for q in logs[k:k+128])==list(range(128))for k in range(0,1024,128))
        assert all(len(r["weights"])==len(r["adam"])==64 for r in logs[99:110])
        assert f["end"]==logs[-1]["weights"] and f["end"]!=f["start"]
        assert sum(r["new_pieces"]for r in logs)==8*f["course"]
        combined[a]=logs
    for k in ("batch","pieces","live","new_live","new_pieces"):
        arms=TRAIN[1:] if k=="new_pieces"else TRAIN
        assert len({pin([r[k]for r in combined[a]])for a in arms})==1


def timings(record,visits,costs):
    choose=record["method"]
    assert choose in ("serial","shared")
    times={}
    for q in costs:
        key=q["method"],q["stage"],q["n"]
        assert key not in times and key[1]in ("check","exam","repeat")
        assert 0<=key[2]<24 and 0<q["ms"]<3600000
        assert q["digest"]==visits[key[2]]["proof"]
        if key[0]=="shared":
            assert q["hits"]==60 and 80<q["calls"]<100 and 0<q["saved"]<q["steps"]
        else:
            assert key[0]=="serial" and q["script"]==record["code"]
            assert q["calls"]==q["hits"]==q["steps"]==q["saved"]==-1
        times[key]=q
    for method in ("serial","shared"):
        used=[q for q in costs if q["method"]==method]
        if not used:continue
        assert {q["n"]for q in used if q["stage"]=="check"}=={1,12}
        assert len({q["script"]for q in used})==1
        assert sum(q["ms"]for q in used if q["stage"]=="check")<3600000
    for j,v in enumerate(visits):
        assert times[choose,"exam",j]["ms"]==v["ms"]
        assert times[choose,"repeat",j]["ms"]==v["again"]


def analyse(table):
    result={k:[]for k in ("groups","summary","changes","gates")}
    seen=set()
    originals={(r["seed"],r["n"]):r for r in rows("lines","intermission")
               if r["arm"]=="coupled"and r["role"]=="route"}
    assert table["runs"]
    for record in table["runs"]:
        i=record["seed"]
        assert 1<=i<=3 and i not in seen
        seen.add(i)
        take={k:[v for v in table[k] if v["seed"]==i]for k in RAW[1:]}
        assert all(pin(records)==record[k]for k,records in take.items())
        assert record["design"]==STAMP[i-1] and record["charge"]==0
        practice(i,record,take["fits"],take["steps"])
        visits=take["cases"]
        assert [r["n"]for r in visits]==list(range(24))
        assert sum(r["ms"]for r in visits)<3600000 and sum(r["again"]for r in visits)<3600000
        timings(record,visits,take["times"])
        grouped=defaultdict(list)
        sets=defaultdict(list)
        checks=defaultdict(list)
        assert len(take["lines"])==24*20*len(ARMS)
        for r in take["lines"]:
            n,a,p=r["n"],r["arm"],r["panel"]
            assert a in ARMS and p in PANELS and 0<=n<24
            if p in ("early","late") and a=="direct":
                rec=originals[i,trace.key(i)[2*n+r["idx"]][p]]
                assert rec["signature"]==r["signature"] and rec["internal"]==r["internal"]
            grouped[a,n,p].append(r)
            checks[n,p if p=="late"else"early"].append(r["before"])
        assert all(len(set(v))==1 for v in checks.values())and len(checks)==48
        for j,z in enumerate(visits):
            assert z["proof"]==z["repeat"]
            assert z["lines"]==pin([r for r in take["lines"]if r["n"]==j])
        snapshots={}
        for a in ARMS:
            for p in PANELS:
                many=[group(i,a,n,p,grouped[a,n,p])for n in range(24)]
                result["groups"].extend(many)
                sums={k:sum(q[k]for q in many)for k in (*SCORES,*GROUPS)}
                assert sums["active"]==(96 if p in PAIRED else 48)
                assert sums["total"]==(192 if p in PAIRED else 48)
                snapshots[a,p]=dict(seed=i,arm=a,panel=p,groups=len(many),**sums)
                result["summary"].append(snapshots[a,p])
                sets[a,p]=many
        differences={}
        for a in TRAIN:
            for b in ARMS:
                if a==b:continue
                for p in PANELS:
                    paired=[(point(x),point(y))for j in range(24)for x,y in
                            zip(grouped[b,j,p],grouped[a,j,p],strict=True)]
                    delta=transitions(sets[b,p],sets[a,p])
                    delta["inner_lost"]=sum(u["inner"]>v["inner"]for u,v in paired)
                    delta["inner_gained"]=sum(u["inner"]<v["inner"]for u,v in paired)
                    delta["unsafe_new"]=sum(u["unsafe"]<v["unsafe"]for u,v in paired)
                    delta["valid_lost"]=sum(u["valid"]>v["valid"]for u,v in paired)
                    delta["command_lost"]=sum(u["needed"]>v["needed"]for u,v in paired)
                    delta["new_wrong"]=sum(u["wrong"]<v["wrong"]for u,v in paired)
                    for k in ("true","correct"):
                        delta[k+"_repair"]=sum(u[k]<v[k]for u,v in paired)
                        delta[k+"_spoil"]=sum(u[k]>v[k]for u,v in paired)
                    result["changes"].append(dict(seed=i,arm=a,base=b,panel=p,**delta))
                    if a=="parallel":differences[b,p]=delta
        result["gates"].append(dict(seed=i,**gate(snapshots["parallel","novel"],
                snapshots["parallel","known"],differences,snapshots["direct","novel"])))
    assert all(set(x["seed"]for x in y)==seen for y in table.values())
    return result


def verify():
    report=analyse({k:list(rows(k,"tack"))for k in RAW})
    for k,v in report.items():assert list(rows(k,"tack"))==v,k
    for q in report["summary"]:
        print("TACK",*[q[k]for k in ("seed","arm","panel","choice","full","free","inner",
                                     "true","unsafe","invalid")])
    for v in report["gates"]:print("TACK gate",v)


if __name__=="__main__":verify()
