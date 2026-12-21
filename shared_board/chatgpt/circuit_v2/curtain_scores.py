"""Check CURTAIN outputs against the measured page histories before publication."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from curtain_run import BODY,PHASES,EVENTS,PAPER,GAINS,config,digest,grade
from longview_scores import SheetAlphabet,ALPHABET
from foldback_cases import LABELS

HOME=report.DATA


def get(path):
    return report.read(path.relative_to(HOME))


def check(t,arm,i,phase,port,codec):
    tag=dict(arm=arm,seed=i,phase=phase)
    suffix=phase+arm+str(i)
    p=HOME/("v2curtain"+suffix)
    if not (p/"settings.json").exists():
        return
    q=HOME/("v2foldback"+suffix)
    old=get(q/"result.json")
    prev=get(q/"settings.json")
    cfg=get(p/"settings.json")
    assert cfg==config(q,prev,old)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","gains","protected","sites","views")},
               **cfg["gains"],**cfg["code"]))
    if not (p/"result.json").exists():
        return
    z=get(p/"result.json")
    assert z["config"]==digest(p/"settings.json")
    assert z["words"]==digest(p/"answers.private")
    before=get(q/"replies.private")
    y=get(p/"answers.private")
    assert len(y)==len(z["after"])==len(EVENTS)*len(PAPER)*len(GAINS)
    for h in EVENTS:
        for source in PAPER:
            base=h+"_"+source
            for k in GAINS:
                key=k+"_"+base
                out=y[key]
                f=z["after"][key]
                assert len(f)==5 and tuple(out)==LABELS
                if k=="ordinary":
                    assert out==before[base] and f==old["states"][base]
                t["proof"].append(dict(**tag,history=h,view=source,gain=k,seen=f[0],prop=f[1],name=f[2],
                                    first=f[3],visible=f[4]))
                for answers in out.values():
                    assert len(answers)==12
                    for a in answers:
                        cap=cfg["cap"]
                        assert 0<=len(a["ids"])<=cap and all(8<=j<4096 and port.mask[j] for j in a["ids"])
                        assert a["text"]==codec.decode([j-8 for j in a["ids"]])
                        assert a["reason"]==("limit" if len(a["ids"])==cap else "end")
                        assert 0<=a["blocked"]<=min(cap,len(a["ids"])+1)
    src=HOME/("v2longview"+suffix)
    doc=get(src/"untouched.json")
    assert digest(src/"untouched.private")==doc["sha256"]==prev["outputs"]
    result=grade(get(src/"untouched.private"),y,old["rows"])
    for k,values in result.items():
        assert z[k]==values
        for row in values:
            t[k].append(dict(**tag,**row))
    depth=dict(onceballadlarge=12,barebriefbase=6,bareequalres=0)[arm]
    assert len(z["layers"])==depth*2
    seen=set()
    ticks=sum(x["pieces"]+2 for x in old["lights"] if x["source"]=="own")
    for m in z["layers"]:
        assert m["history"] in EVENTS and 1<=m["layer"]<=depth
        seen.add((m["history"],m["layer"]))
        assert 0<=m["nominal_32"]<=m["width"] and m["ticks"]==ticks
        assert 0<=m["preserve_50"]<=m["preserve_10"]<=m["entries"]==m["width"]*12
        for k in ("nominal","step","retained"):
            lo,b,c,d,hi=(m[k+"_"+s] for s in ("least","p10","median","p90","greatest"))
            assert 0<=lo<=b<=c<=d<=hi and lo<=m[k+"_mean"]<=hi+1e-12
            if k!="nominal":
                assert hi<=1
        t["layers"].append(dict(**tag,**m))
    assert len(seen)==2*depth
    fields=("update","old","alternative","requested","donor","visible_a","visible_b",
            "opening_a","opening_b","opening_on_page","name_on_page","unambiguous","ended","blocked")
    for g in GAINS:
        for h in EVENTS:
            for origin in PAPER:
                cases=[x for x in z["rows"] if (x["gain"],x["history"],x["source"])==(g,h,origin)]
                assert [x["j"] for x in cases]==list(range(12))
                for sel,batch in (("all",cases),("extended",[x for x in cases if x["long"]])):
                    t["groups"].append(dict(**tag,gain=g,history=h,source=origin,subset=sel,n=len(batch),
                                       **{k:sum(x[k] for x in batch) for k in fields}))
    t["checks"].append(dict(**tag,seconds=z["time"],proof=digest(p/"result.json"),
                         words=z["words"],replay=4*4*12,total=len(z["rows"])*4))


def emit():
    if not any(HOME.glob("v2curtain*/settings.json")):
        return
    from tokenizers import Tokenizer
    f=HOME/"v2books/edition1/alphabet.json"
    assert digest(f)==ALPHABET
    port=SheetAlphabet(f)
    codec=Tokenizer.from_file(str(f))
    t=defaultdict(list)
    for i in range(1,4):
        for a in BODY:
            for phase in PHASES:
                check(t,a,i,phase,port,codec)
    print("CURTAIN",len(t["checks"]),len(t["rows"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1250):
            report.output("curtain_"+k+"_%02d.csv"%(1+j//1250),rows[j:j+1250])


if __name__=="__main__":
    emit()
