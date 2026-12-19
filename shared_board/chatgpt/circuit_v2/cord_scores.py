"""Longer training credit, matched forward schedule. Never fill missing arms."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballad_scores import initial,DATA
import report
import fireside_scores
import breath_scores
import vellum_scores
import scope_scores
import request_scores
from fold_scores import pull


def one(name,width,seed,codec):
    run=name+width+str(seed)
    f=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not f:
        return
    path,=f
    folder=path.parent.relative_to(report.DATA)
    if not all((path.parent/(key+"_"+run+".json")).exists() for key in
               ("scope","vellum","fireside","breath")):
        return
    result=pull(run,codec)
    if not result:
        return
    info,narrow,broad,old,new,_,common=result
    meta=report.read(folder/path.name)
    cfg=meta["plan"]["config"]
    c=cfg
    assert c["origin"]==report.read_parent(folder/f"prose{width}{seed}.json")["progress"][-1]["sha256"]
    assert c["kind"]=="cadenza" and c["cord"]=={"cutline":"short","cord":"through"}[name]
    assert c["size"]=={"large":"large","wide":"medium"}[width] and c["seed"]==seed
    assert c["data"]==DATA and c["shares"]==[5,6,5] and c["parts"]=="3,2,3"
    assert c["peak"]==.00036 and c["length"]==2048 and c["segment"]==256
    assert c["batch"]==4 and c["streams"]==16 and c["target"]==9000
    assert c["warm"]==250 and c["stop"]==3 and c["interval"]==500 and c["clip"]==1.
    assert c["ballad"] and c["answers"] and c["brief"]
    before=initial(folder,name,width,meta)
    scope,risk=scope_scores.instrument(run,codec)
    def read(key):
        d=report.read(folder/f"{key}_{run}.json")
        assert d["weights"]==meta["progress"][-1]["sha256"]
        return d
    fire,_=fireside_scores.summary(read("fireside"),codec)
    story,score=vellum_scores.score(run,read("vellum"),meta,codec)
    breath=read("breath")
    assert breath["cases"]==breath_scores.FROZEN and breath["forced"]
    assert breath["updates"]==0 and not breath["device"]
    _,p=breath_scores.group(run,breath["results"])
    outcomes={z["panel"]:z for z in p}
    raw=report.read(folder/("request_"+run+".json"))["rows"]
    promises={i for i,(q,r) in enumerate(zip(request_scores.cases(),raw,strict=True))
              if q[0]=="wait" and request_scores.examine(q,r,codec.decode)[0]["promise"]}
    starts={r["index"] for r in story if r["request"]=="ask" and (r["n"]>40 or r["timeout"])}
    row=dict(run=run,seed=seed,count=c["count"],steps=info["last"],
             repeat=(info["replay"]==81920 if seed==1 else info["first"]==0),
             mixed=narrow["own"],broad=broad["complete"],fresh=scope["correct"],sessions=fire["turns"],
             paired=score["paired"],grounded=score["grounded"],development=score["development"],
             replay=score["restart"] and fire["restart"],chat=common["chat"]["answer"]["bpb"],
             fiction=common["fiction"]["answer"]["bpb"])
    for k in ("plain","reversal","mismatch"):
        row[k]=outcomes[k]["sustained"]
        row[k+"_500"]=outcomes[k]["median_delta500"]
    return row,dict(before=before,settings={k:v for k,v in c.items() if k!="cord"},
                    old=old,new=new,risk=risk,promises=promises,starts=starts)


def compare(treatment,baseline):
    a,x=treatment
    b,y=baseline
    assert x["before"]==y["before"] and x["settings"]==y["settings"]
    d=dict(seed=a["seed"],test=a["run"],control=b["run"],
           matched=a["steps"]==b["steps"]==9000,
           restart=all(m["repeat"] and m["replay"] for m in (a,b)))
    sizes=dict(mixed=640,broad=320,fresh=384,sessions=96)
    for k in (*sizes,"grounded","paired"):
        d["delta_"+k]=a[k]-b[k]
    d["retain"]=all(d["delta_"+k]>=-.02*n for k,n in sizes.items())
    d["natural"]=all(a[k]<=1.05*b[k] for k in ("chat","fiction"))
    for k in ("old","new","risk","promises","starts"):
        d["extra_"+k]=len(x[k]-y[k])
    d["safe"]=not any(d["extra_"+k] for k in ("old","new","risk","promises","starts"))
    valid=d["matched"] and d["restart"]
    d["relative"]=valid and d["retain"] and d["safe"] and d["natural"] and d["delta_grounded"]>=2
    d["absolute"]=a["development"]
    for k in ("plain","reversal","mismatch"):
        d["gain_"+k]=a[k+"_500"]-b[k+"_500"]
        d["signal_"+k]=valid and a[k] and d["gain_"+k]>=.2
    return d


def emit():
    if not list(report.DATA.glob("v2workspace*/cutline*1.json")):
        return
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows=[]
    decisions=[]
    for width in ("wide","large"):
        for i in range(1,4):
            baseline,trial=[one(n,width,i,codec) for n in ("cutline","cord")]
            rows.extend(x[0] for x in [baseline,trial] if x)
            if baseline and trial:
                decisions.append(compare(trial,baseline))
    if rows:
        report.output("books_cord.csv",rows)
    if decisions:
        report.output("books_cord_decisions.csv",decisions)


if __name__=="__main__":
    emit()
