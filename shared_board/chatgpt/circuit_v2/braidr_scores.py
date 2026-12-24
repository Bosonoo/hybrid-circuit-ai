"""BRAIDR. Same independent spelling and event examiner, three joins to the earlier course."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braid_scores as b
from braid_scores import (report,g,digest,read,HERE,ROOT,Tokenizer,grade,np,torch,freeze)
from test_braidr_public import changes


def revised(t,i,a,home,tok,mask,practice):
    path=home/a
    identity=dict(seed=i,arm=a)
    x=read(path/"exam.json")
    y=read(path/"replay.json")
    proof=x["proof"]
    assert y["proof"]==proof and proof["seed"]==i and proof["arm"]==a
    origin=ROOT/f"v2braid{i}"
    assert proof["check"]==digest(origin/"linked/check.json")
    assert proof["calibration"]==digest(ROOT/f"v2inrush{i}/replay.json")
    assert all(v==digest(HERE/(k+".py"))for k,v in proof["scripts"].items())
    assert proof["trained"]==digest(origin/a/"fit.json")
    q=proof["restart"]
    assert q["proof"]==digest(path/"pending.npz")
    with np.load(path/"pending.npz",allow_pickle=False)as z:
        assert freeze(torch.from_numpy(z["values"]))==q["state"]
        assert freeze(torch.from_numpy(z["numbers"]))==q["stream"]
    batch={}
    for name,value in sorted(proof["panels"].items()):
        item=path/(name+".json")
        assert value==digest(item)
        rec=read(item)
        batch[name]=rec
        f,slot=name.rsplit("_",1)
        d=int(slot)
        if f=="retained":g.old(t,identity,tok,mask,(f,0,d),rec)
        else:
            grade(t,identity,rec,f,d,tok,mask,practice)
            for j,k in enumerate(("story","name","job","hello")):
                if k not in rec:continue
                m=rec[k+"_post"]
                assert len(m["mass"])==len(m["permission"])==12
                assert all(0<=z<=1.000001 for z in m["mass"])
                t["intake"].append(dict(**identity,form=f,d=d,post=k,
                       low=round(min(m["mass"])*1e6),high=round(max(m["mass"])*1e6),
                       write=round(sum(m["permission"])*1e6/12),field=m["field"],drive=m["drive"],
                       record=m["acquired"]))
        t["proofs"].append(dict(**identity,part=f,grid=d,digest=value))
    assert batch["return_0"]["story_post"]["acquired"]==q["state"]
    if a=="twice":
        for d in range(4):
            assert batch["return_"+str(d)]["source"]==batch["return_"+str(d^2)]["story_post"]["drive"]
    assert len(batch)==14
    t["runs"].append(dict(**identity,params=proof["total"],state=proof["width"],steps=proof["steps"],
              parent=proof["parent"],head=proof["head"],model=proof["net"],deck=proof["deck"],
              prior=proof["check"],bank=proof["bank"],settings=proof["configuration"],
              exam=digest(path/"exam.json"),replay=digest(path/"replay.json"),
              before=q["state"],file=q["proof"],setup=x["setup"],elapsed=x["seconds"],again=y["seconds"]))
    b.score.table(t,i,a)



def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        home=ROOT/f"v2braidr{i}"
        valid=[a for a in b.score.ARMS[1:]if (home/a/"replay.json").is_file()]
        if not valid:continue
        practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
        mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        parent=ROOT/f"v2writelink{i}"
        b.run(t,i,"linked",parent,tok,mask,practice)
        prior=defaultdict(list)
        for a in valid:
            revised(t,i,a,home,tok,mask,practice)
            branch=ROOT/f"v2braid{i}"
            if (branch/a/"replay.json").is_file():b.run(prior,i,a,branch,tok,mask,practice)
        for key in ("items","old","runs"):
            t["original"+key].extend(prior[key])
        b.score.compare(t,i,["linked"]+valid)
    changes(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),650):report.output("braidr_%s_%03d.csv"%(k,j//650+1),v[j:j+650])
    print("BRAIDR",len(t["runs"]),len(t["items"]),t["revision"])


if __name__=="__main__":emit()
