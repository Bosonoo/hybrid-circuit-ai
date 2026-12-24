"""WORKVOTE. Frozen examiner. Reuse the actual first two posts and verify signed prefixes."""
from pathlib import Path
from time import monotonic
import sys,os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workvoice_run as old
import workvote_probe as probe
from workvoice_run import w,y,cases,page,signed,original,seal,NAMES,OTHER

FRESH=("Which job could help now? One word only.",
       "Which item is working now? One word only.",
       "What will the village notice now? One word only.")


def site(h,i):
    assert i in (1,2,3)
    return h/f"v2workvote{i}"


def scripts():
    return {**old.scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))
        for n in ("workvote_run","workvote_probe")}}


def opened(root,key,j,row,atlas):
    p=root/(key+"_"+str(j)+".npz")
    ref=row["checkpoints"][j]
    assert w.digest(p)==ref["file"]
    t,pane,arr=old.restore(p,atlas)
    assert original.stamp(arr)==ref["state"]
    return t,pane


def result(net,task,donor,role,drafts,votes,scores):
    # The examiner first looks up the correct label after free generation.
    def index(plan,word):
        return net.sensor.table[plan["original"][word]]
    target=index(task,NAMES[role])
    rival=index(task,OTHER[role])
    d=index(donor,NAMES[role])if donor is not None else -1
    contact=int(net.readout.letters[target,0])
    assert contact>=0 and bool(net.mask[contact])
    changes={}
    for k,v in drafts.items():
        s=votes[k][0]
        z=scores[k][0]
        top=int(s.argmax())
        win=int(top==target and (s>=s[target]).sum()==1)
        assert s.shape==(131,) and torch.isfinite(z[contact])
        changes[k]=dict(**v,vote=seal(s),rival=int(top==rival),selected=win,
          vote_rank=int((s>s[target]).sum())+1,piece_rank=int((z>z[contact]).sum())+1,
          weight=float(s[target]),margin=float(s[target]-s[rival]),
          chance=float(z.softmax(0)[contact]),first_right=int(v["ids"][0]==contact),
          donor_top=int(d>=0 and top==d))
    return changes


def visit(net,atlas,face,root,key,task,row,donor,again,small=False):
    archive={}
    times=range(len(row["checkpoints"]))
    for j in (reversed(times)if again else times):
        cfg,_=page(atlas,face,task,j+1)
        other=None
        if donor is not None:
            name,_,record=donor
            if len(record["checkpoints"])>j:
                o,_=opened(root,name,j,record,atlas)
                other=probe.prior(o.person.core.working.speech)
        conditions=[(k,v,t)for k,qq in (("old",task["original"]["ask"][1:]),("new",FRESH))
                    for v,t in enumerate(qq)]
        assert len(conditions)==6
        if small:conditions=conditions[:1]+conditions[3:]
        for form,role,text in reversed(conditions)if again else conditions:
            t,pane=opened(root,key,j,row,atlas)
            tag,drafts,votes,scores=probe.fork(net,t,pane,atlas,cfg,text,other,again)
            if form=="old"and not role:
                previous=row["probes"][j]
                assert all({**tag,**drafts["base"]}[k]==v for k,v in previous.items())
            values=result(net,task,donor[1] if other is not None else None,role,drafts,votes,scores)
            assert values["sham"]==values["base"]
            q=f"{j}_{form}_{role}"
            archive[q]=dict(**tag,form=form,j=j,role=role,donor=seal(*other)if other else "",
                            mark=w.stamp(text),answers=values)
    return archive


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert mode in ("exam","replay","check")
    again=mode=="replay"
    start=monotonic()
    root=old.site(h,i)
    first=w.read(root/"replay.json")["proof"]
    assert w.read(root/"exam.json")["proof"]==first and first["scripts"]==old.scripts()
    net,_,receipt=y.system.load(h,i,y.READERS["pair"])
    face=receipt["source"]["earlier"]["face"]
    atlas,stamp=y.desk.surface.atlas(h)
    assert net.clock.net.style=="off"and receipt["policy"]==first["policy"]and first["atlas"]==stamp
    dest=site(h,i)
    proof=dict(seed=i,source=w.digest(root/"replay.json"),policy=first["policy"],atlas=stamp,
               scripts=scripts(),cases={})
    tasks={}
    for form in cases.PANELS:
        for j,plan in enumerate(cases.cases(form)):
            key=form+"_%02d"%j
            p=root/(key+".json")
            assert w.digest(p)==first["cases"][key]
            tasks[key]=(plan,w.read(p))
    def paired(key):
        if not key.startswith("paired"):return None
        other="paired_%02d"%(int(key[-2:])^1)
        assert tasks[key][0]["original"]["job"]!=tasks[other][0]["original"]["job"]
        return (other,*tasks[other])
    if mode=="check":
        name="paired_00"
        a,b=[visit(net,atlas,face,root,name,*tasks[name],paired(name),k,True)for k in (False,True)]
        assert a==b
        print("WORKVOTE",i,"parent, zero change, donor, alternate wording, restart verified",flush=True)
        return
    dest.mkdir(parents=True,exist_ok=True)
    for key in (reversed(tuple(tasks))if again else tasks):
        y.room(h)
        v=visit(net,atlas,face,root,key,*tasks[key],paired(key),again)
        proof["cases"][key]=signed(dest,key,v,again)
        print("WORKVOTE",i,mode,key,round(monotonic()-start,2),flush=True)
    if again:assert w.read(dest/"exam.json")["proof"]==proof
    out=dest/(mode+".json")
    if out.exists():assert w.read(out)["proof"]==proof
    else:w.write(out,dict(proof=proof,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
