"""WORKSHEET. Validate both trajectories before releasing anonymous scores and learning curves."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worksheet_mask import trial,fit,pin,sha,setup,verify,room,gather,ARMS,c
from worksheet_marks import RATINGS
from report import output


def measure(h,i,a,cfg):
    tag=dict(seed=i,arm=a)
    d=fit.workspace(h,i,a)
    z=verify(d/"check.json")
    v=verify(d/"device.json")
    assert v["parity"]==z["parity"] and v["source"]==sha(Path(__file__).with_name("schoolroom_device.py"))
    params=z["cfg"]
    assert params["arm"]==a and params["training"]==fit.code()
    assert params["weights"]==list(fit.teach.WEIGHTS[a])
    start,end=[fit.read_phase(d,p,params)for p in ("pre","fit")]
    assert end["tape"][:110]==start["tape"]and end["replayed"]==10
    assert start["engine"]==end["engine"]==v["engine"]
    assert end["mark"]["file"]==cfg["fit"]
    table=[]
    for step in end["tape"]:
        entry={k:step[k]for k in ("sample","ticks","live","pieces","correct","chat","written","starts",
                           "began","kept","later","raw","sources",*c.DOMAINS,*["hit_"+k for k in c.DOMAINS])}
        for k in ("grad","first","cost","delta"):
            entry[k]=round(step[k]*1.e9)if k in step else -1
        for k,x in enumerate(step["norms"]):entry["group"+str(k)]=round(x*1.e9)
        for k,x in enumerate(step["terms"]):entry["loss"+str(k)]=round(x*1.e9)
        for k in ("gradients","model","optim"):entry[k]=step.get(k,"none")
        table.append(dict(**tag,step=step["j"],**entry,disagree=step.get("disagreed",-1),stamp=pin(step)))
    weights={k:round(100*w)for k,w in zip(c.DOMAINS,params["weights"],strict=True)}
    logs=dict(**tag,author=cfg["model"],parent=cfg["original"],course=params["source"]["course"],
           training=pin(params),total=params["total"],tuned=params["adjust"],**weights,
           initial=verify(fit.workspace(h,i,"balanced")/"check.json")["cfg"]["first"],cache=params["checkpoint"],fixed=params["frozen"],start=params["first"],
           driver=v["source"],device=pin(v),calibration=pin(v["parity"]),checks=v["parity"]["correct"],
           step100=start["mark"]["file"],final=cfg["fit"],steps=pin(table),replay=end["replayed"],
           warm=max(start["warm"],end["warm"]),peak=max(start["peak"],end["peak"]),
           pre_ms=round(1000*start["seconds"]),fit_ms=round(1000*end["seconds"]))
    return logs,table


def extract(row,x,q,doc,ref,card,rank,bits):
    y=doc["log"][q]
    item=dict(**row,kind=q,request=pin(x),before=y["before"]or"none",after=y["after"],
              answer=pin(y["text"]),symbol=pin(c.tidy(y["text"])),target=pin(c.tidy(ref)),
              ended=int(y["ended"]),bad=y["bad"],pieces=len(y["ids"]),raw=int(y["attempt"][0]!=3),
              sent=int(y["ids"][0]!=3),prior=int(y["solo"][0]!=3),main=y["order"],
              forced=int(y["attempt"]!=y["ids"]),lexical=int(y["attempt"]!=y["solo"]),
              initial=pin(y["ids"][0]),base=pin(y["solo"][0]),proposal=pin(y["attempt"][0]),
              gate=round(y["quiet"]*1.e6),route=round(y["route"]*1.e6),stamp=pin(y),card=card,
              rank=rank,mask=bits)
    item["ok"]=c.outcome(item)
    return item


def arm_rows(i,a,study,keys,ranks,marks,summary):
    cfg,stamp,bundle=study
    answers=[]
    visits=[]
    for r,x,y in bundle:
        doc=x["proof"]["data"]
        tag=dict(seed=i,arm=a,panel=r["panel"],j=r["j"],rev=r["rev"])
        truth=c.answers_for(r)
        block=[]
        for kind,message in trial.prompts(r).items():
            key=keys[a,r["j"],r["rev"]]if kind=="tell"else"none"
            block.append(extract(tag,message,kind,doc,truth[kind],key,ranks.get(key,0),marks.get(key,0)))
        visits.append(dict(**tag,author=cfg["model"],case=pin(r),exam=x["digest"],repeat=y["digest"],
                      saved=doc["saved"],receipt=pin(block),ms=round(x["seconds"]*1.e3),again=round(y["seconds"]*1.e3)))
        answers.extend(block)
    tag=dict(seed=i,arm=a,deck=cfg["deck"],source=pin(cfg),model=cfg["fit"],author=cfg["model"],
             parent=cfg["original"],exam=stamp,repeat=stamp,runner=cfg["runner"],cards=summary,
             visits=pin(visits),answers=pin(answers))
    return tag,visits,answers


def review(h,i,options):
    many,code,grades=options
    arms=ARMS[:many]
    story,keys,ranks,digest=gather(h,i,arms)
    assert code==digest and len(ranks)==len(grades.split())
    marks={}
    for key,n in ranks.items():
        s=grades.split()[n-1]
        assert len(s)==4 and set(s)<={"0","1"}
        marks[key]=int(s,2)
    data={k:[]for k in c.RAW}
    for a in arms:
        source,v,q=arm_rows(i,a,story[a],keys,ranks,marks,digest)
        data["origins"].append(source)
        data["visits"].extend(v)
        data["answers"].extend(q)
        if a!="parent":
            summary,tape=measure(h,i,a,story[a][0])
            data["training"].append(summary)
            data["steps"].extend(tape)
    return data


def report(h):
    data={k:[]for k in c.RAW}
    for i,options in sorted(RATINGS.items()):
        for k,v in review(h,i,options).items():data[k].extend(v)
    assert data["origins"]
    data.update(c.aggregate(**data))
    for k,v in data.items():
        for j in range(0,len(v),480):output(f"worksheet_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(c.rows(k,c.STUDY))==v,k
    c.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
