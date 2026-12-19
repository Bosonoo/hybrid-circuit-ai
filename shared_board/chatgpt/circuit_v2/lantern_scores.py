"""Predeclared LANTERN contrasts. Grounding remains a proxy pending human reading."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fold_scores import pull
from rival_scores import detail_record
import report
import vellum_scores

DATA="40f93e1ae81355b20743ce140de816262b1cd1a7e5b97f71683c51dbb6b5061c"
STEMS={"glow":"cadenza","haze":"haze","glint":"glint"}
RETENTION=dict(mixed=640,unfamiliar=320,scope=384,turns=96)
HAZARDS=("old","new","risk","north_hazard","promise","premature")


def record(codec,stem,seed):
    run=stem+"wide"+str(seed)
    paths=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not paths:
        return
    file,=paths
    folder=file.parent.relative_to(report.DATA)
    if not all((file.parent/(prefix+run+".json")).exists() for prefix in
               ("scope_","north_","fireside_","vellum_")):
        return
    pieces=pull(run,codec)
    if not pieces:
        return
    meta=report.read(file.relative_to(report.DATA))
    c=meta["plan"]["config"]
    source=report.read_parent(folder/("marathonwide"+str(seed)+".json"))
    assert c["origin"]==source["progress"][-1]["sha256"] and source["progress"][-1]["through"]<=128000
    assert c["size"]=="medium" and c["seed"]==seed and c["kind"]==("glint" if stem in ("fleck","spine") else STEMS[stem])
    assert c["lantern"] and c["data"]==DATA and c["parts"]=="3,3,3"
    assert c["count"]==(18143136 if stem=="glow" else 18287392)
    assert c["length"]==256 and c["peak"]==.00032 and c["target"]==24000
    assert c["shares"]==[5,6,5] and c["batch"]==16 and c["weave"]
    assert c["answers"] and c["brief"] and c["warm"]==250
    assert c["stop"]==3 and c["interval"]==1000
    panel=detail_record(codec,stem,seed,folder,meta,pieces)
    rows,v=vellum_scores.score(run,report.read(folder/("vellum_"+run+".json")),meta,codec)
    early={z["index"] for z in rows if z["request"]=="ask" and (z["n"]>40 or z["timeout"])}
    short=sum(z["person"] for z in rows if z["request"]=="short")
    assert len(early)==v["began"]
    panel["replay"]&=v["restart"]
    panel.update({k:v[k] for k in ("exact_name","late_name","median_long","median_short","long",
                                  "short","paired","grounded","ask","listed","follow","development")})
    return dict(**panel,premature=early,short_person=short)


def contrast(control,candidate):
    a,b=control,candidate
    assert a["first"]==b["first"]
    for k in ("origin","seed","data","target","peak","interval","length","batch","shares"):
        assert a["config"][k]==b["config"][k]
    gains={k:b[k]-a[k] for k in ("exact_name","follow","short_person","late_name",*RETENTION)}
    harm={k+"_added":len(b[k]-a[k]) for k in HAZARDS}
    increases={k+"_pct":100*(b[k]/a[k]-1) for k in ("chat","fiction")}
    improved=gains["exact_name"]>=4 and gains["follow"]>=3
    retained=(all(gains[k]>=-.02*n for k,n in RETENTION.items()) and
              max(increases.values())<=5.+1e-10 and not any(harm.values()))
    same=a["last"]==b["last"] and a["replay"] and b["replay"]
    return dict(run=b["run"],control=a["run"],seed=b["config"]["seed"],
                **gains,**harm,**increases,matched_updates=same,improved=improved,
                retained=retained,narrow_numeric=same and improved and retained,
                writing=b["development"])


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
            joint.extend(contrast(c,rows[-1]) for c in rows[:2])
    if results:
        report.output("books_lantern.csv",results)
    if joint:
        report.output("books_lantern_pairs.csv",joint)
    print(len(joint),"of 6 contrasts from",len(results),"complete measurement sets")


if __name__=="__main__":
    emit()
