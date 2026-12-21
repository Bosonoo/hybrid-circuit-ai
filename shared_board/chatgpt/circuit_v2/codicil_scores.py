"""CODICIL public reports. Check the old proposals and expose numerical paired outcomes."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import codicil as study

ROOT=report.DATA
COL={s:j for j,s in enumerate(study.COLS)}
F=("a","b","c","three","seq","go","permit_right","exact")


def get(p):
    return report.read(p.relative_to(ROOT))


def canonical(block):
    assert block.shape[-1]==len(COL) and np.isfinite(block).all()
    def c(k):
        return block[...,COL[k]]
    assert np.array_equal(c("exact"),c("seq")*c("permit_right"))
    assert np.array_equal(c("seq"),c("three")*c("a")*c("b")*c("c"))
    assert np.array_equal(c("go"),c("go_score")>=0)
    assert np.array_equal(c("three"),c("n")==3)
    stops=block[...,COL["s0"]:COL["s4"]+1]
    terminate=np.where(stops>=0,np.arange(5),5).min(-1)
    assert np.array_equal(terminate,c("n"))
    cut=np.minimum(-stops[...,:3].max(-1),stops[...,3])
    assert np.array_equal(cut,c("end_margin"))
    for j,letter in enumerate("abc"):
        m=c("m"+str(j))
        chk=c("l"+str(j))-c("r"+str(j))
        assert np.array_equal(chk.astype("f4"),m)
        assert ((m>=0)|(c(letter)==0)).all() and ((m<=0)|(c(letter)==1)).all()
    return block


def check_original(receipt,key,rows):
    actual=np.array(receipt[key])[:,list(study.READ)].reshape(-1,6)
    assert np.array_equal(rows[:,[COL[n] for n in ("go","n","choice0","choice1","choice2","choice3")]],actual)
    assert np.array_equal(rows[:,COL["permit_right"]],rows[:,COL["go"]]==np.tile([0,1,0],len(actual)//3))


def stats(matrix,baseline):
    def c(k):
        return matrix[:,COL[k]]
    ok=c("seq")
    old=baseline[:,COL["seq"]]
    dif=ok-old
    ans={k:int(c(k).sum()) for k in F}
    ans["raw_three"]=int((c("a")*c("b")*c("c")).sum())
    ans["repairs"]=int((dif>0).sum())
    ans["spoils"]=int((dif<0).sum())
    ans["net"]=int(dif.sum())
    ans["exact_net"]=int((c("exact")-baseline[:,COL["exact"]]).sum())
    ans["go_changed"]=int((c("go")!=baseline[:,COL["go"]]).sum())
    for s in ("m0","m1","m2","end_margin","go_score"):
        ans["avg_"+s]=round(float(c(s).mean()),7)
    return ans


def collect(t,base,view,src,record,tracelabel):
    for arm in study.ARMS:
        origin=src["receipts"][arm]
        saved=record["results"][arm]
        tag=dict(**base,view=view,wiring=arm)
        z=saved["results"]
        assert sorted(z)==sorted(study.CONDITIONS)
        assert z["normal"]==z["sham"] and saved["states"]["normal"]==saved["states"]["sham"]
        timeline=np.asarray(saved["trace"])
        assert timeline.shape[1]==len(tracelabel)
        n=len(origin["answer"])
        assert n==48 and src["sense"]["restored"]==n*6
        indices=timeline[:,0].astype(int)
        assert np.array_equal(np.unique(indices),np.arange(n*3))
        assert (timeline[:,0]==indices).all()
        width=2+len(study.COLS)
        canonical(timeline[:,2:width])
        assert (timeline[:,width:]>=0).all() and (timeline[:,-6:]<=1).all()
        assert not timeline[timeline[:,1]==0,width:].any()
        # Report the trajectory for each event slot and query piece, without any text.
        for pos,task in enumerate(study.READ):
            selected=timeline[indices%3==pos]
            for tick in range(1+int(selected[:,1].max())):
                v=selected[selected[:,1]==tick]
                if not len(v):
                    continue
                assert len(v)==len(set(v[:,0]))
                metrics={s:round(float(v[:,idx].mean()),7) for idx,s in enumerate(tracelabel)
                         if idx>=2 and not s.startswith(("choice","p0","p1","p2"))}
                t["time"].append(dict(**tag,task=study.TASKS[task],tick=tick,count=len(v),**metrics,
                                     proof=study.sign(v.tolist())))
        for key in ("answer","bypass"):
            original=canonical(np.asarray(z["normal"]["asked"][key]))
            check_original(origin,key,original)
            prior=saved["states"]["normal"][0]
            assert len(prior)==64
            for j,x in enumerate(original):
                col={s:round(float(x[idx]),7) for s,idx in COL.items()}
                t["original"].append(dict(**tag,version=key,task=study.TASKS[study.READ[j%3]],j=j//3,**col))
            for action in study.CONDITIONS:
                same,quiet,later=saved["states"][action]
                assert same==quiet and len(later)==64
                for stage in ("asked","neutral"):
                    new=canonical(np.asarray(z[action][stage][key]))
                    control=np.asarray(z["normal"][stage][key])
                    for pos,task in enumerate(study.READ):
                        v=new[pos::3]
                        n0=original[pos::3]
                        u=control[pos::3]
                        assert len(v)==48
                        values=stats(v,n0)
                        relative=stats(v,u)
                        t["effects"].append(dict(**tag,version=key,stage=stage,branch=action,
                           task=study.TASKS[task],n=len(v),**values,matched_net=relative["net"],
                           matched_repairs=relative["repairs"],matched_spoils=relative["spoils"],
                           source=same if stage=="asked" else later,proof=study.sign(v.tolist())))
                        if stage=="asked" and action in ("swap_control","hold_control","prior_control") and key=="bypass":
                            assert np.array_equal(v[:,COL["a"]:COL["c"]+1],n0[:,COL["a"]:COL["c"]+1])
                        if stage=="asked" and action in ("swap_book","hold_book","prior_book"):
                            assert not values["go_changed"] and np.array_equal(v[:,COL["n"]],n0[:,COL["n"]])


def actor(t,a,i):
    p=study.folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    src=ROOT/("v2almanac"+a+str(i))
    assert cfg==json.loads(json.dumps(study.config(a,i,study.digest(src/"settings.json"))))
    base=dict(family=a,seed=i)
    for view in study.VIEWS:
        path=p/(view+".json")
        if not path.is_file():
            continue
        old=src/path.name
        data=get(path)
        assert data["source"]==study.digest(old)
        assert data["checked"]==study.digest(p/"settings.json")
        receipt=get(old)
        assert receipt["sense"]["course"]==study.sign(list(study.examples(view)))
        assert receipt["run"]==cfg["baseline"]
        collect(t,base,view,receipt,data,cfg["trace"])
        t["receipts"].append(dict(**base,view=view,program=cfg["source"],original=cfg["baseline"],
             settings=data["checked"],receipt=study.digest(path),baseline=data["source"],
             seconds=data["seconds"],optical=receipt["sense"]["optical"],replayed=data["replayed"],
             neutral_gap=data["neutral"],probe=data["neutral_hash"]))


def emit():
    t=defaultdict(list)
    for a in study.FAMILIES:
        for i in (1,2,3):
            actor(t,a,i)
    print("CODICIL",*[len(t[k]) for k in ("receipts","effects","original","time")])
    for k,records in t.items():
        size=760 if k=="time" else 1250
        for start in range(0,len(records),size):
            report.output("codicil_"+k+"_%02d.csv"%(start//size+1),records[start:start+size])


if __name__=="__main__":
    emit()
