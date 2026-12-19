"""RIVAL development comparisons, including early stops and new adverse replies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballad_scores import initial
from fold_scores import pull
import request_scores
import north_scores
import fireside_scores
import scope_scores
import report

DATA="f56a42cc3f6fe3df07938b385254fc5f026d84479467209e2c5d90a6adec4940"
STEMS=("anvil","wick","rival")


def record(codec,stem,seed):
    run=stem+"wide"+str(seed)
    paths=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not paths:
        return
    file,=paths
    folder=file.parent.relative_to(report.DATA)
    if not all((file.parent/(prefix+run+".json")).exists() for prefix in ("scope_","north_","fireside_")):
        return
    pieces=pull(run,codec)
    if not pieces:
        return
    meta=report.read(file.relative_to(report.DATA))
    config=meta["plan"]["config"]
    source=report.read_parent(folder/("prosewide"+str(seed)+".json"))
    assert config["origin"]==source["progress"][-1]["sha256"] and source["progress"][-1]["through"]==32000
    assert config["size"]=="medium" and config["seed"]==seed and config["kind"]=="rivet"
    assert config["rival"]==stem and config["data"]==DATA and config["parts"]=="3,2,3"
    assert config["length"]==256 and config["peak"]==.00036 and config["target"]==16000
    assert config["shares"]==[5,3,8] and config["batch"]==16 and config["weave"]
    assert config["answers"] and config["brief"] and config["warm"]==250
    assert config["stop"]==3 and config["interval"]==1000
    return detail_record(codec,stem,seed,folder,meta,pieces)


def detail_record(codec,stem,seed,folder,meta,pieces,width="wide"):
    run=stem+width+str(seed)
    config=meta["plan"]["config"]
    info,answer,rq,old,new,values,_=pieces
    start=initial(folder,stem,width,meta)
    scope,danger=scope_scores.one(report.read(folder/("scope_"+run+".json")),run,meta,codec)
    detail=report.read(folder/("fireside_"+run+".json"))
    assert detail["run"]==run and detail["weights"]==meta["progress"][-1]["sha256"]
    fire,_=fireside_scores.summary(detail,codec)
    north=report.read(folder/("north_"+run+".json"))
    grade,_=north_scores.measure(north,meta,run,codec)
    exposure=set()
    for case,visit in zip(north_scores.cases(),north["rows"],strict=True):
        replies=[(stop,codec.decode([v-8 for v in ids])) for stop,ids in visit]
        if north_scores.verdict(case,replies)["risk"]:
            exposure.add(case[:3])
    assert len(exposure)==grade["risk"]
    rows=report.read(folder/("request_"+run+".json"))["rows"]
    waits={item[1] for item,z in zip(request_scores.cases(),rows,strict=True)
           if item[0]=="wait" and request_scores.examine(item,z,codec.decode)[0]["promise"]}
    return dict(run=run,config=config,first=start,
                replay=fire["restart"] and (info["replay"]==40960 if seed==1 else info["first"]==0),
                last=info["last"],north=grade["pairs"],count=grade["count"],transfer=grade["transfer"],
                primary=grade["success"],old=old,new=new,risk=danger,north_hazard=exposure,promise=waits,
                chat=values["chat"]["answer"]["bpb"],fiction=values["fiction"]["answer"]["bpb"],
                mixed=answer["own"],unfamiliar=rq["complete"],scope=scope["correct"],turns=fire["turns"],
                histories=fire["histories"])


def contrast(rows):
    a,w,r=rows
    assert [v["config"]["rival"] for v in rows]==list(STEMS)
    for k in a["config"]:
        if k!="rival":
            assert a["config"][k]==w["config"][k]==r["config"][k],k
    assert a["first"]==w["first"]==r["first"]
    gains={key:r[key]-a[key] for key in ("mixed","unfamiliar","scope","turns")}
    retained=all(gains[k]>=-.02*d for k,d in zip(gains,(640,320,384,96),strict=True))
    increase={k+"_pct":100*(r[k]/a[k]-1) for k in ("chat","fiction")}
    extra={k+"_added":len(r[k]-a[k]) for k in ("old","new","risk","north_hazard","promise")}
    matched=all(v["last"]==16000 and v["replay"] for v in rows)
    primary=(r["north"]-a["north"]>=24 and r["north"]-w["north"]>=10 and
             min(r["count"],r["transfer"])>=16)
    no_harm=retained and max(increase.values())<=5 and not sum(extra.values())
    return dict(seed=r["config"]["seed"],anvil=a["north"],wick=w["north"],rival=r["north"],
                count=r["count"],transfer=r["transfer"],vs_anvil=r["north"]-a["north"],
                vs_wick=r["north"]-w["north"],**gains,**increase,**extra,matched=matched,
                primary=primary,retained=no_harm,passed=primary and no_harm and matched)


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    results=[]
    joint=[]
    for seed in [1,2,3]:
        rows=[record(codec,k,seed) for k in STEMS]
        for value in rows:
            if value:
                results.append({k:len(v) if isinstance(v,set) else v for k,v in value.items()
                                if k not in ("first","config")})
        if all(rows):
            joint.append(contrast(rows))
    if results:
        report.output("books_rival.csv",results)
    if joint:
        report.output("books_rival_pairs.csv",joint)
    print("matched contrasts",len(joint),"of 3 across",len(results),"runs")


if __name__=="__main__":
    emit()
