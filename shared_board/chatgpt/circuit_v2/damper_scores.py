"""Read-only validation and publication of DAMPER synthetic outcomes."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damper_run as run
from damper_totals import KINDS,ARMS,OLDER,recount,choice
import report

w=run.w


def study(t,i):
    p=report.DATA/f"v2damper{i}"
    if not (p/"replay.json").exists():return
    exam,again=[report.read((p/(a+".json")).relative_to(report.DATA))for a in ("exam","replay")]
    proof=exam["proof"]
    assert proof==again["proof"] and proof["files"]==run.methods()and proof["seed"]==i
    q=proof["proofs"]
    def checked(file,seal):
        row=report.read(file.relative_to(report.DATA))
        assert w.digest(file)==seal
        return row
    held=checked(p/"cases.json",proof["cases"])
    original=report.DATA/f"v2penrest{i}"
    root=report.DATA/f"v2penrestr{i}"
    parent=checked(root/"replay.json",q["review"])["proof"]
    assert parent["cases"]==q["earlier"]and parent["files"]==run.extra.fkeys()
    docs=checked(root/"cases.json",q["earlier"])
    early=checked(original/"replay.json",parent["proofs"]["earlier"])["proof"]
    assert early["files"]==run.base.fkeys()
    assert len(docs)==6768 and len(held)==400 and w.stamp(held)==q["cases"]
    assert q["course"][0]["labels"]==early["proofs"]["targets"]
    assert set(proof["runs"])=={k+"_"+a for k,a in product(KINDS,ARMS)}
    assert all(proof["method"][k]==v for k,v in dict(
        steps=512,rate=.0015,batch=64,params=137507).items())
    t["study"].append(dict(seed=i,**proof["method"],legacy=q["review"],layout=q["images"],
        glyphs=q["glyphs"],previous=q["old"],tokens=q["new"],inputs=w.stamp(q["course"]),
        unique=q["course"][1]["unique"],cases=q["cases"],source=w.stamp(proof["files"]),
        exam=w.digest(p/"exam.json"),replay=w.digest(p/"replay.json"),
        seconds=exam["seconds"],again=again["seconds"]))
    combined={}
    batches={}
    for kind in KINDS:
        reference=checked(original/(kind+".json"),early["runs"][kind])
        control=checked(root/(kind+".json"),parent["runs"][kind])
        for arm in ARMS:
            key=dict(seed=i,kind=kind,arm=arm)
            label=kind+"_"+arm
            record=checked(p/(label+".json"),proof["runs"][label])
            info=record["training"]
            assert info["start"]==reference["practice"]["final"]
            out=record["held"]
            assert [len(out[s]["outputs"])for s in ("new","old","more")]==[400,2880,3888]
            if arm=="start":
                assert info["start"]==info["trained"] and not info["steps"]
                assert out["old"]==reference["held"]and out["more"]==control["control"]
            else:
                assert info["start"]!=info["trained"]==w.digest(p/(label+".f32"))
                assert len(info["steps"])==512
                assert info["first"]==batches.setdefault("rehearsal",info["first"])
                sig=[info[k]for k in ("course","labels","exposure")]
                assert sig==batches.setdefault(arm,sig)
                for step,(loss,norm)in enumerate(info["steps"],1):
                    t["steps"].append(dict(**key,step=step,loss=loss,norm=norm))
            t["fits"].append(dict(**key,start=info["start"],param=info["trained"],fit=proof["runs"][label],
                elapsed=exam["elapsed"][label],repeat=again["elapsed"][label],exposure=info["exposure"],
                order=info.get("first","none"),inputs=info.get("course","none"),labels=info.get("labels","none"),
                gap=max(o["logits"]for o in out.values()),diff=sum(o["diff"]for o in out.values())))
            for r,a in zip(held,out["new"]["outputs"]):
                t["notices"].append(dict(**key,**r,pause=a[0],talk=a[1],story=a[2],decision=choice(a)))
            combined[label]=[choice(x)for s in OLDER for x in out[s]["outputs"]]
    combined["truth"]=[r["gold"]for r in docs]
    for root,offset,size in (("old",0,2880),("more",2880,3888)):
        for j in range(0,size,144):
            votes={k:"d"+"".join(map(str,v[offset+j:offset+j+144]))for k,v in combined.items()}
            t["votes"].append(dict(seed=i,collection=root,offset=j,**votes))
    recount(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for name,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("damper_%s_%02d.csv"%(name,j//700+1),rows[j:j+700])
    print("DAMPER",{k:len(v)for k,v in t.items()})


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    emit()
