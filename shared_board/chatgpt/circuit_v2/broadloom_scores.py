"""Verify BROADLOOM serial and branching evidence. External data stays private."""
from pathlib import Path
import sys,os
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom_read as runner
from broadloom_read import train,base,replay,w,case,read,torch,sha,wire
import broadloom_counts as stats
import loom_scores as score


def histories(root,s,i,proof,mask):
    saved=proof["serial"]["saved"]
    place=runner.place(root,i)
    f=place/"history_ongoing.pt"
    assert sha(f)==saved["pin"] and f.stat().st_size==saved["bytes"]
    rest=torch.load(f,map_location="cpu",weights_only=True)
    assert base.digest((rest["body"],rest["matrix"]))==rest["valid"]==saved["tag"]
    assert proof["serial"]["rows"]["0"]["memory"]==saved["tag"]
    assert case.old.digest(w.paired(i))==train.PINS[i-1]
    for j,(script,goals,no,question) in enumerate(w.paired(i)):
        ref=proof["serial"]["rows"][str(j//12)]
        branches=ref["branches"]
        assert branches["present"]==branches["sham"]and len(branches)==5
        turns=[*ref["events"],ref["replacement"],*(branches[k]for k in stats.TWINS)]
        desired=(*goals,"",goals[1],"",goals[1],"")
        fields=defaultdict(int)
        for k,(z,val)in enumerate(zip(turns,desired,strict=True)):
            main=list(s.ids(val))+[3] if val else [3]
            used,raw,bad=score.outcome(z,j%12,mask)
            for label,match in (("exact",used==main),("raw",raw==main),
                      ("routed",z["mode"][j%12]==2),("hush",z["mode"][j%12]==1),
                      ("tied",z["ties"][j%12]),("bad",bool(bad))):
                fields[label]+=int(match)<<k
        assert len(turns)==11
        yield dict(course=root.name,seed=i,j=j,**fields)


def measurements(tab,root,s,i,ref):
    course=root.name
    d=train.folder(root,i,"joint")
    final=read(d/"fit.json")
    pilot=read(d/"pre.json")
    cfg=final["config"]
    obj,opt,pin=train.new(s,i,"joint",course)
    assert cfg==pin and base.restore(d,obj,opt,cfg,100)==pilot["tape"][:100]
    pools=case.course(i)
    accounts=set()
    contexts=set()
    utterances=set()
    tests=set()
    for p in case.TAGGED:
        for a,b,_ in case.heldout(i,p):
            tests.add(a[0])
    for a,b,y,q in w.paired(i):
        tests.update((*a,y,q))
    curves=final["tape"]
    for j,a in enumerate(curves,1):
        rows=w.draw(i,j,pools)
        assert a["step"]==j and case.old.digest(rows)==a["digest"]
        start=20 if j%2 else 0
        for k,(front,ask,goal,mode,gap,stop,native,missing,cond)in enumerate(rows):
            accounts.add(front)
            contexts.add(front)
            utterances.add(ask)
            if start<=k<start+12:
                contexts.add(missing)
                utterances.add(ask+cond)
            if j%3==0:utterances.add(gap)
            if k<8:utterances.add(stop)
            if k<12:utterances.add(native)
        tab["curve"].append(dict(seed=i,course=course,**{k:a[k]for k in
           ("step","digest","loss","grad","words","active","conditional","depth","decisions",
            "hush","silent","pairs","targets","owner_words")}))
    assert not (contexts|utterances)&tests
    assert len(curves)==case.STEPS
    tab["lessons"].append(dict(seed=i,course=course,model=ref["net"],parent=cfg["base"],first=cfg["first"],
        active=cfg["active"],extra=cfg["state"],rng=cfg["rng"],rate=cfg["rate"],clip=cfg["clip"],
        pilot=pilot["elapsed"],seconds=final["seconds"],elapsed=final["elapsed"],start=ref["initial"],
        end=ref["last"],fit=ref["fit"],primary=len(accounts),contexts=len(contexts),queries=len(utterances),
        words=sum(r["owner_words"]for r in curves),signals=sum(92+r["silent"]for r in curves),
        depth_labels=2048*48,targets=sum(r["targets"]for r in curves),code=wire.stamp(cfg["extra_code"]),
        input_hash=case.old.digest([r["digest"]for r in curves])))


def grade(src,out):
    tab=defaultdict(list)
    for i in (1,2,3):
        arms=[k for k in train.LESSONS if (train.root(out,k)/f"v2loom{i}"/"normal_repeat.json").is_file()]
        if not arms:continue
        parent,s=base.setup(src,i)
        old=score.verify_ordinary(src,i)
        mask=read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        for course in arms:
            home=train.root(out,course)
            obj,ref=train.load(home,s,i)
            row,proof=score.authenticate(home,i,"normal",runner)
            pin=proof["pin"]
            assert pin["current"]==ref and pin["clock"]==old["check"]
            assert pin["mask"]==replay.freeze(torch.tensor(mask,dtype=torch.bool))
            measurements(tab,home,s,i,ref)
            row.update(steps=ref["config"]["steps"],replay=10,deck=ref["config"]["sites"],serial=train.PINS[i-1],
                       ongoing=proof["serial"]["saved"]["pin"])
            tab["runs"].append(dict(course=course,**row))
            tab["items"]+=stats.labelled(score.summarize_new(proof,i,"normal",mask,s.ids),course)
            tab["prior"]+=stats.labelled(score.summarize_old(proof,i,"normal",mask,old),course)
            tab["histories"].extend(histories(home,s,i,proof,mask))
            print("BROADLOOM",course,i,row["proof"][:16],flush=True)
        del parent,s
    assert tab["runs"]
    tab.update(stats.calculate(tab))
    score.export(tab,"broadloom")
    stats.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    src,out=map(Path,sys.argv[1:3])
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    grade(src,out)
