"""MOOR comparison. Report matched and unmatched training separately."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import candid_scores
import keel_scores
from fold_scores import pull
from rival_scores import detail_record
from lantern_scores import RETENTION
from book_cell import make,count
from keel_cases import DURATIONS

DATA="5ecf1ebbbae025828b3447f7417669fc7f5c6b439becb1efddfa246dc2e69992"
KINDS=("skiff","hull","moor")


def record(codec,kind,seed):
    run=kind+"base"+str(seed)
    files=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not files:
        return
    file,=files
    folder=file.parent.relative_to(report.DATA)
    if not all((file.parent/(prefix+"_"+run+".json")).exists() for prefix in
               ("scope","north","fireside","candid","keel")):
        return
    pieces=pull(run,codec)
    if not pieces:
        return
    meta=report.read(file.relative_to(report.DATA))
    parent=report.read_parent(folder/("prosebase"+str(seed)+".json"))
    cfg=meta["plan"]["config"]
    assert cfg["origin"]==parent["progress"][-1]["sha256"] and parent["progress"][-1]["through"]==32000
    assert cfg["size"]=="small" and cfg["seed"]==seed and cfg["kind"]==kind
    assert cfg["moor"] and cfg["weave"] and cfg["data"]==DATA and cfg["parts"]=="3,3,3"
    assert cfg["shares"]==[5,3,8] and cfg["batch"]==16 and cfg["length"]==256
    assert cfg["peak"]==.00036 and cfg["target"]==18000 and cfg["interval"]==1000 and cfg["stop"]==3
    assert cfg["answers"] and cfg["brief"] and cfg["warm"]==250
    net=make(kind,"small",False)
    assert count(net)==cfg["count"]
    panel=detail_record(codec,kind,seed,folder,meta,pieces,width="base")
    a=report.read(folder/("candid_"+run+".json"))
    assert a["run"]==run and a["weights"]==meta["progress"][-1]["sha256"]
    mixed,_=candid_scores.summary(a,codec)
    z,_=keel_scores.unpack(file.with_name("keel_"+run+".json"),codec)
    panel.update(parameters=count(net),state=sum(x.numel() for t in net.initial(1) for x in t),
                 slots=net.slots,candid=mixed["late"],candid_pass=mixed["passed"])
    panel["replay"]&=mixed["restart"] and all(p["restart"] for p in z)
    for level in DURATIONS:
        live,swap,dry=[next(p for p in z if p["delay"]==level and p["mode"]==mode)
                       for mode in ("live","swap","dry")]
        panel[level]=live["pairs"]
        panel[level+"_first"]=live["first"]
        panel[level+"_dry"]=dry["pairs"]
        panel[level+"_switched"]=swap["switched_first"]
    return panel


def contrast(child,parent):
    assert child["first"]==parent["first"]
    for key in ("origin","seed","count","data","target","peak","interval","length","batch","shares"):
        assert child["config"][key]==parent["config"][key]
    gains={k:child[k]-parent[k] for k in (*DURATIONS,"candid",*RETENTION)}
    extra={k+"_added":len(child[k]-parent[k]) for k in ("old","new","risk","north_hazard","promise")}
    safe=all(value==0 for value in extra.values())
    retained=all(gains[k]>=-.02*n for k,n in RETENTION.items())
    target=gains["long"]>=6 and child["long"]>=8 and gains["short"]>=-2 and gains["candid"]>=8
    exact=child["replay"] and parent["replay"]
    matched=child["last"]==parent["last"]
    return dict(run=child["run"],control=parent["run"],seed=child["config"]["seed"],
                **gains,**extra,exact=exact,matched_updates=matched,
                passed=target and safe and retained and exact and matched)


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows=[]
    reports=[]
    for seed in (1,2,3):
        series=[record(codec,k,seed) for k in KINDS]
        for value in series:
            if value:
                rows.append({k:len(v) if isinstance(v,set) else v for k,v in value.items()
                             if k not in ("first","config")})
        if all(series):
            reports.extend(contrast(series[-1],a) for a in series[:2])
    if rows:
        report.output("books_moor.csv",rows)
    if reports:
        report.output("books_moor_pairs.csv",reports)
    print(len(reports),"of 6 MOOR comparisons from",len(rows),"measurement sets")


if __name__=="__main__":
    emit()
