"""CUEBOOK. Only score from complete evidence and independently decoded piece IDs."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import stagecraft_scores as base
from stagecraft_scores import grade,Tokenizer,r,c,w
import cuebook_run as u
import cuebook_wire as wire
import cuebook_receive as cr

LARGE="onceballadlarge"
ACTORS=("barebriefbase",LARGE,"bareequalres")
NAMES=("idle","brief","occupation","instrument","result")
COMPARE=("structure","role","tool","detail","signal","triple","success","strict","short_all",
         "answer_job","answer_tool","answer_effect","instant","delayed","complete")
H=report.DATA.resolve()


def get(p):return report.read(p.relative_to(H))


def story_summary(dest,key,reference,tok,mask,records):
    base.measure(dest,key,reference,tok,mask,records)
    for z in dest["items"][-192:]:
        z["triple"]=z["structure"]*z["role"]*z["tool"]*z["signal"]
        z["answers"]=sum(z["answer_"+k]for k in ("job","tool","effect"))
    for t in dest["panels"][-2:]:
        chosen=[z for z in dest["items"][-192:]if z["form"]==t["form"]]
        t["triple"]=sum(z["triple"]for z in chosen)
        t["answers"]=sum(z["answers"]for z in chosen)
        t["all_triple"]=sum(all(z["triple"]for z in chosen if z["j"]==j)for j in range(24))


def gates(dest,key,idx,data):
    f,d,b=idx
    for k,trace in data["trace"].items():
        obs=data["output"][k]
        stats=np.array(trace["gates"])
        ids=np.array(obs["ids"])
        assert stats.shape==ids.shape+(5,) and len(ids)==12
        live=ids!=-1
        assert (stats>=0).all() and (stats<=10000).all()
        assert (abs(stats.sum(-1)-10000*live.astype(int))<=2).all() and not stats[~live].any()
        for j,x in enumerate(stats):
            count=int(live[j].sum())
            first=x[0]
            labels=x[:count].argmax(-1)
            top=np.bincount(labels,minlength=5)
            maximum=x.max(0)
            assert 0<=trace["changes"][j]<=count
            dest["voltages"].append(dict(**key,form=f,change=d,j=b*12+j,task=k,used=count,
                changed=trace["changes"][j],mark=w.stamp(x.tolist()),
                **{"at_"+n:int(v) for n,v in zip(NAMES,first,strict=True)},
                **{"max_"+n:int(v)for n,v in zip(NAMES,maximum,strict=True)},
                **{n:int(v)for n,v in zip(NAMES,top,strict=True)}))


def decisions(dest,key,repeated):
    sources=dest["panels"][-8:]
    old=dest["old"][-384:]
    entries=dest["items"][-768:]
    for f in c.FORMS:
        a={z["arm"]:z for z in sources if z["form"]==f}
        main=a["learned"]
        off=a["off"]
        gain=main["triple"]-max(off["triple"],a["scrambled"]["triple"])
        swap=main["triple"]-a["exchange"]["triple"]
        drop=max(off["old_"+k]-main["old_"+k]for k in c.TYPES[4:])
        before={(z["j"],z["task"]):z["exact"]for z in old if z["arm"]=="off"}
        silence=sum(before[z["j"],z["task"]]and not z["exact"]for z in old if z["arm"]=="learned"and z["task"]=="stop")
        ok=int(repeated and main["role"]>=.60*96 and main["tool"]>=.50*96 and main["signal"]>=.40*96
                and main["triple"]>=.30*96 and gain>=.15*96 and swap>=.15*96 and main["answers"]>=.60*288
                and main["structure"]>=off["structure"]-5 and drop<=1 and silence==0)
        dest["decision"].append(dict(**key,form=f,role=main["role"],device=main["tool"],signal=main["signal"],
              joint=main["triple"],baseline=off["triple"],shuffled=a["scrambled"]["triple"],
              exchange=a["exchange"]["triple"],minimum_gain=gain,donor_drop=swap,exact=main["answers"],
              damage=off["structure"]-main["structure"],old_loss=drop,new_speech=silence,
              replay=int(repeated),passes=ok))
        data={(z["arm"],z["j"],z["change"]):z for z in entries if z["form"]==f}
        for arm in ("off","scrambled","exchange"):
            comparisons=[(data[arm,j,k],data["learned",j,k])for j in range(24)for k in range(4)]
            same=sum(z["story_hash"]==y["story_hash"]for z,y in comparisons)
            for field in COMPARE:
                fixes=sum(y[field]>z[field]for z,y in comparisons)
                harms=sum(y[field]<z[field]for z,y in comparisons)
                assert fixes-harms==main[field]-a[arm][field]
                dest["changes"].append(dict(**key,form=f,against=arm,measure=field,old=a[arm][field],
                                 revised=main[field],fixed=fixes,spoiled=harms,identical_stories=same))


def study(dest,actor,i,ref,tok,queries):
    big=actor==LARGE
    key=dict(author=actor,seed=i)
    p=H/("v2cuebook"+actor+str(i))
    if big:p=p/"cuebook"
    if not(p/"settings.json").exists():return
    earlier=H/("v2seafoldcourse"+str(i))/"course_aligned" if big else u.b.folder(H,actor,i)
    parent=p.parent/"course_aligned" if big else earlier
    setup=get(p/"settings.json")
    assert setup["seed"]==i and setup["data"]==u.PLAN[i-1] and setup["arms"]==list(wire.ARMS)
    source=setup["source"]
    assert source["actor"]==actor and source["stream"]==u.PLAN[i-1]
    assert source["author"]==w.digest(parent/"fit.json")
    if big:
        q=H/("v2cuebooksource"+str(i))
        pack=get(q/"receipt.json")
        assert pack["cue"]==source["methods"] and pack["inputs"]==u.PLAN[i-1]
        assert pack["base"]==w.digest(earlier.parent/"manifest.json")
        fit=get(parent/"fit.json")
        prep=get(parent/"pre.json")
        assert fit["updates"][:10]==prep["updates"][-10:] and fit["witness"]==prep["witness"]
        assert fit["method"]["parent"]==w.PARENTS[i-1]and fit["method"]["input"]==pack["base"]
        assert fit["trained"]==w.digest(parent/"editable.f32")
        for z,step in ((prep,"pre"),(fit,"fit")):
            for row,elapsed in zip(z["updates"],z["seconds"],strict=True):
                dest["writer"].append(dict(**key,stage=step,**row,seconds=elapsed))
        dest["refit"].append(dict(**key,pre=w.digest(parent/"pre.json"),fit=w.digest(parent/"fit.json"),
             parent=fit["method"]["parent"],trained=fit["trained"],anchor=prep["anchor"],
             witness=fit["witness"],seconds=prep["wall"]+fit["wall"],peak=max(prep["peak"],fit["peak"]),
             exact_layer=int(get(earlier/"fit.json")["trained"]==fit["trained"])))
    else:assert source["code"]==u.source()
    record=dict(**key,setup=w.digest(p/"settings.json"),author_fit=source["author"],
        base=setup["writer"],words=setup["memory"],training=setup["ticks"],inputs=setup["data"],
        trial=setup["order"],rate=setup["rate"],batch=setup["block"],epochs=setup["epochs"],
        framework=setup["framework"],replay=0)
    dest["fit"].append(record)
    if not(p/"training.json").exists():return
    result=get(p/"training.json")
    assert result["settings"]==record["setup"]
    facts=result["evidence"]
    assert facts["reader"]==w.digest(p/"reader.f32")==setup["memory"]and result["mixture"]==w.digest(p/"mixture.f32")
    assert facts["gate"]==2795 and facts["learnt"]==21401
    record.update(source=w.digest(p/"training.json"),input=result["input"],labels=result["labels"],
          parameters=facts["learnt"]+facts["gate"],width=facts["columns"],
          tails=facts["letters"],mixture=result["mixture"],build=result["build"],prep=result["read"],seconds=result["seconds"])
    if (p/"checks.json").exists():
        rec=get(p/"checks.json")
        assert rec["contacts"]==setup["memory"]and rec["mixture"]==result["mixture"]
        dest["checks"].append(dict(**key,**rec))
    for phase in ("memory","query"):
        assert len(facts[phase])==(360 if phase=="memory"else 180)
        for j,(loss,norm) in enumerate(facts[phase],1):
            dest["reader"].append(dict(**key,kind=phase,step=j,risk=loss,norm=norm))
    for arm,details in result["records"].items():
        assert details["values"]==w.digest(p/(arm+".f32"))
        assert len(details["updates"])==8*math.ceil(details["rows"]/256)
        for j,(risk,norm,n,hits,same) in enumerate(details["updates"],1):
            dest["steps"].append(dict(**key,arm=arm,step=j,loss=risk,grad=norm,count=n,match=hits,aligned=same))
        for j,group in enumerate(details["classes"]):
            dest["practice"].append(dict(**key,arm=arm,target=NAMES[j],gate=details["values"],
                                     rows=details["rows"],**dict(zip(NAMES,group,strict=True))))
    if not(p/"exam.json").exists():return
    exam=get(p/"exam.json")
    proof=exam["proof"]
    assert proof["start"]==setup["writer"]and proof["deck"]==w.stamp(queries) and proof["fit"]==record["source"]
    assert proof["code"]==w.digest(report.HERE/"cuebook_read.py")
    assert get(earlier/"exam.json")["proof"]==get(earlier/"replay.json")["proof"]
    earlier_marks=get(earlier/"exam.json")["proof"]
    replay=(p/"replay.json").exists()
    record.update(exam=w.digest(p/"exam.json"),wall=exam["wall"],state=proof["width"],ticks=sum(proof["ticks"].values()),
        live=proof["clock"],identical_model=int((earlier_marks["final"]if big else earlier_marks["trained"])==setup["writer"]))
    if replay:
        doc=get(p/"replay.json")
        assert doc["proof"]==proof
        record.update(replay=1,recount=w.digest(p/"replay.json"),again=doc["wall"])
    for arm in wire.ARMS:
        groups={}
        for idx in r.EXAM:
            k=r.part(idx)
            f=p/(arm+"_"+k)
            assert w.digest(f)==proof["results"][arm][k]
            case=get(f)
            groups[idx]=case["output"]
            if arm=="off":
                assert w.digest(earlier/k)==earlier_marks["results"][k]
                previous=get(earlier/k)
                fields=set(previous)-{"account"}
                same=sum(z==v for field in fields for z,v in zip(previous[field]["ids"],case["output"][field]["ids"],strict=True))
                dest["baseline"].append(dict(**key,form=idx[0],change=idx[1],group=idx[2],
                   n=len(fields)*12,same=same,exact=int(previous==case["output"]),hash=w.digest(f)))
                if not big:assert previous==case["output"]
            else:gates(dest,dict(**key,arm=arm),idx,case)
        story_summary(dest,dict(**key,arm=arm),ref,tok,queries["legal"],groups)
    decisions(dest,key,replay)


def emit():
    dest=defaultdict(list)
    file=H/"v2books/edition1/alphabet.json"
    assert w.digest(file)==w.ALPHABET
    tok=Tokenizer.from_file(str(file))
    for i in (1,2,3):
        ref=grade.corpus(i)
        queries=u.b.pack.prompts(H,i)
        for actor in ACTORS:study(dest,actor,i,ref,tok,queries)
    base.write_all("cuebook",dest)


if __name__=="__main__":emit()
