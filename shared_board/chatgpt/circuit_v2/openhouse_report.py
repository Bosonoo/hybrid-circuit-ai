"""OPENHOUSE. Publish scores and replay proofs. The responses and credentials never enter Git."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_counts as c
from openhouse_counts import chat,ROLES
from openhouse_marks import RATINGS
from openhouse_mask import gather,trial,fit,hear,setup,pin,ARMS,indices,rows,BITS
from pilothouse_report import utterance,ask
from report import output


def mapped(i,old,files):
    scores=[dict(v)for v in old]
    index=[{q:n for n,q in enumerate(sorted(g),1)}for g in old]
    for k,count in enumerate((2,5)):
        reference,grades=RATINGS[i][k]
        rank,digest=files[k]
        bits=grades.split()
        assert digest==reference and len(rank)==len(bits)
        for key,pos in rank.items():
            assert key not in old[k]
            val=bits[pos-1]
            assert set(val)<={"0","1"}and len(val)==count
            scores[k][key]=val
            index[k][key]=pos+len(old[k])
    return scores,index


def trace(i,a,p,n,u,v,score,idx,labels):
    group=trial.group(p)[n]
    tag=dict(seed=i,arm=a,panel=p,j=n)
    logs=[]
    for k,z in enumerate(u["proof"]["data"]["log"]):
        r=z["reply"]
        key=labels[a,p,n,k]
        bit=score.get(key,"00")if key=="none"else score[key]
        natural,useful=map(int,bit)
        line=dict(**tag,k=k,role=ROLES[k],cue=pin(group[k]),state=r["state"],before=z["before"]or"none",
                  reply=pin(z),answer=pin(r["text"]),raw=int(z["raw"][0]!=3),sent=int(z["ids"][0]!=3),
                  ended=int(r["ended"]),bad=r["attempts"],pieces=r["pieces"],words=r["length"],
                  decision=z["order"],drive=pin(z["prob"]),rate=round(z["prob"][z["order"]]*1.e6),
                  card=key,rank=idx.get(key,0),natural=natural,useful=useful)
        line["ok"]=chat.outcome(line)
        logs.append(line)
    return dict(**tag,exam=u["digest"],repeat=v["digest"],saved=u["proof"]["data"]["saved"],
                ms=round(1000*u["seconds"]),again=round(1000*v["seconds"]),logs=pin(logs),
                whole=int(all(z["ok"]for z in logs))),logs


def old_visit(i,a,n,x,y,score,idx,labels):
    v=x["proof"]["data"]
    scenario=hear.deck(i)[n]
    lab=labels[a,"desk",n,0]
    answers="00000"if lab=="none"else score[lab]
    tag=dict(seed=i,arm=a,n=n,j=scenario["j"],scene=scenario["scene"])
    group=[]
    for k,((role,prompt),z,pulse)in enumerate(zip(scenario["turns"],v["history"],v["pulse"],strict=True)):
        target=scenario["endpoint"]if role=="route"else scenario["location"]if role=="place"else ""
        strict,loose=ask(target,z)
        gap=v["checks"][0]["gap"] if role=="route" else []
        detail=utterance(z)
        assert detail["request"]==pin(prompt)
        group.append(dict(**tag,k=k,role=role,**detail,target=pin(target),exact=strict,short=loose,
              distance=scenario["depth"],before_story=scenario["first"],flip=scenario["invert"],**pulse,
              internal=int(bool(gap)and min(gap)>1.e-6),width=len(gap),margins=pin(gap),
              gap=round(min(gap)*1.e6)if gap else 0))
    return dict(**tag,study=pin(scenario),logs=pin(group),signature=lab,rank=idx.get(lab,0),
             digest=x["digest"],repeat=y["digest"],ms=round(x["seconds"]*1000),again=round(y["seconds"]*1000),
             state=v["snapshot"],**dict(zip(BITS,map(int,answers),strict=True))),group


def export(h,i):
    cfg,books,labels,old,files=gather(h,i)
    score,idx=mapped(i,old,files)
    data={k:[]for k in c.RAW[1:]}
    for a in ARMS:
        for p in c.PANELS:
            for n in indices(p):
                r,l=trace(i,a,p,n,*books[a,p,n],score[0],idx[0],labels)
                data["visits"].append(r)
                data["lines"].extend(l)
        for n in indices("desk"):
            r,l=old_visit(i,a,n,*books[a,"desk",n],score[1],idx[1],labels)
            data["original"].append(r)
            data["speech"].extend(l)
    d=fit.workspace(h,i)
    initial=fit.verify(d/"check.json")
    before,last=[fit.read_phase(d,p,initial["cfg"])for p in ("pre","fit")]
    assert before["tape"]==last["tape"][:110]
    for r in last["tape"]:
        raw={k:r[k]for k in ("j","sample","ticks","live","pieces","correct","chat","written",
                            "starts","began","later","kept","raw","sources")}
        for f in ("grad","first","cost","delta"):
            raw[f]=round(r[f]*1.e9)if f in r else -1
        for k,v in enumerate(r["norms"]):raw["group"+str(k)]=round(v*1.e9)
        for k,v in enumerate(r["terms"]):raw["loss"+str(k)]=round(v*1.e9)
        for k in ("gradients","model","optim"):raw[k]=r.get(k,"none")
        data["steps"].append(dict(seed=i,**raw,mismatch=r.get("disagreed",-1),stamp=pin(r)))
    seen=[set(),set()]
    for (_,p,_,_),key in labels.items():
        if key!="none":seen[int(p=="desk")].add(key)
    marks=[pin(sorted((q,score[k][q])for q in block))for k,block in enumerate(seen)]
    config=initial["cfg"]
    part=dict(seed=i,parent=cfg["parent"]["model"],pupil=cfg["pupil"]["model"],
              training=pin(config),base=cfg["parent"]["fit"],fresh=cfg["parent"]["fresh"],
              total=config["total"],adjust=config["adjust"],course=config["source"]["course"],
              first=config["first"],fixed=config["frozen"],cache=config["checkpoint"],
              step100=before["mark"]["file"],final=last["mark"]["file"],model=last["mark"]["model"],
              replay=last["replayed"],warm=max(before["warm"],last["warm"]),peak=max(before["peak"],last["peak"]),
              pre_ms=round(before["seconds"]*1.e3),fit_ms=round(last["seconds"]*1.e3),
              cards=len(files[0][0]),source=files[0][1],rated=marks[0],
              stories=len(files[1][0]),blind=files[1][1],review=marks[1],
              **{k:pin(v)for k,v in data.items()})
    return dict(models=[part],**data)


def report(h):
    data={k:[]for k in c.RAW}
    for i in sorted(RATINGS):
        for k,v in export(h,i).items():data[k].extend(v)
    data.update(c.total(**data))
    for k,v in data.items():
        for j in range(0,len(v),500):output(f"openhouse_{k}_{j//500+1:03d}.csv",v[j:j+500])
        assert list(rows(k,c.STUDY))==v
    c.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
