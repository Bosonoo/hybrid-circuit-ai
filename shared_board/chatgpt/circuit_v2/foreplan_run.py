"""FOREPLAN. The same evidence applied briefly, repeatedly, or held and exchanged.

The examiner can intervene on a 192-value tensor. It cannot supply an action
or a word of an answer. There is no OS adapter.
"""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import itertools
import sys
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreplan_cell as circuit
import cuebookr_run as source
from cuebookr_run import b,w,room
from cuebookr_lineage import actual,BIG
from beforeword_large import restored
from cuebookr_read import load,Sight,r
from marquee_run import keep

ARMS=("continuous","carry","brief","erase","exchange","role")
IDX=tuple(range(0,24,2))
PANEL=tuple(itertools.product(w.HOLD,range(4)))


def initialise(h,a,i):
    _,p=source.folders(h,a,i)
    if a==BIG:assert (h/("v2dramaturgyr"+str(i))/"marks.json").is_file()
    cfg=w.read(p/"settings.json")
    fit=w.read(p/"training.json")
    first=w.read(p/"exam.json")["proof"]
    assert w.read(p/"replay.json")["proof"]==first and first["learnt"]==w.digest(p/"training.json")
    assert fit["settings"]==w.digest(p/"settings.json")
    net,reader,raw,_,matched=actual(h,a,i,source)
    if a==BIG:current=restored(p,i,cfg,fit)[0]["linked"]
    else:current=load(p,i,cfg,fit,"linked")
    assert w.flat(current)==fit["records"]["linked"]["last"]
    questions=b.pack.prompts(h,i)
    assert w.stamp(questions)==first["deck"]
    mask=torch.tensor(questions["legal"],dtype=torch.bool)
    dice=torch.tensor(questions["noise"],dtype=torch.float64)[:,list(IDX)]
    assert dice.shape==(192,12) and mask[3] and not mask[:3].any()
    action=r.Clock(net,"cpu")
    contact=Sight(reader,raw)
    check=dict(actor=a,seed=i,matched=int(matched),origin=w.digest(p/"replay.json"),
               settings=fit["settings"],training=first["learnt"],reader=w.flat(reader),
               author=w.flat(net),current=w.flat(current),clock=action.proof,deck=first["deck"],
               steps=int(dice.size(0)),state=action.buf.size(1),width=192,arms=list(ARMS),ids=list(IDX),
               files={k:w.digest(Path(__file__).parent/(k+".py"))for k in
                 ("foreplan_run","foreplan_cell","cuebookr_lineage","beforeword_large","cuebookr_cell",
                 "cuebookr_read","marquee_cell","cuebookr_run","cuebook_memory","seafold_read")})
    return (action,reader,current,mask,dice),contact,questions,check


def code(s):return w.stamp([r.freeze(x)for x in (*s.voice,s.intent)])


def statefile(f,s,reverse):
    if f is None:return s
    arrays={k:v.numpy()for k,v in s.voice._asdict().items()}
    arrays["intent"]=s.intent.numpy()
    if not reverse and not f.exists():
        with f.open("xb")as out:np.savez(out,**arrays)
    with np.load(f,allow_pickle=False)as got:
        assert set(got.files)==set(arrays)
        for k,v in arrays.items():
            assert got[k].dtype==v.dtype and got[k].shape==v.shape and got[k].tobytes()==v.tobytes()
        voice=circuit.Activity(*(torch.from_numpy(got[k]) for k in circuit.Activity._fields))
        saved=circuit.State(voice,torch.from_numpy(got["intent"]))
        assert code(saved)==code(s)
        return saved if reverse else s


def roll(kit,s,until,previous=None,continuous=False):
    clock,gate,current,mask,draw=kit
    out=[] if previous is None else list(previous[0])
    errors=[] if previous is None else list(previous[1])
    receipts=[] if previous is None else list(previous[2])
    for t in range(len(out),until):
        if not s.voice.alive.any():break
        s,item,bad,volt=circuit.step(clock,gate,current,s,mask,draw[t],continuous)
        out.append(item)
        errors.append(bad)
        receipts.append(r.freeze(volt))
    return s,(out,errors,receipts)


def finish(kit,s,record,continuous=False):
    s,(out,bad,trace)=roll(kit,s,192,record,continuous)
    ids=torch.stack(out,dim=1).tolist()
    return dict(ids=[[k for k in item if k>=0]for item in ids],
                masked=torch.stack(bad,dim=1).sum(1).tolist(),trace=w.stamp(trace),end=code(s))


def freeze(kit,contact,questions,form,d,save,reverse):
    net,reader,current,mask,draw=kit
    def read(t):
        idx=torch.tensor(IDX)+w.HOLD.index(form)*384+t*96
        return contact.at(idx)
    q=questions[form][d]
    select=lambda k:[q[k][j]for j in IDX]
    _,account=net.advance(select("context"))
    raw,state=net.advance(select("story"),account)
    origin=circuit.begin(reader,current,raw,state,read(d))
    assert origin.intent.shape==(12,192)
    early,pulse=roll(kit,origin,4)
    pause,prefix=roll(kit,early,24,pulse)
    pause=statefile(save,pause,reverse)
    donors=dict(erase=torch.zeros_like(pause.intent),
                exchange=circuit.deposit(current,read(d^1)[1]),
                role=circuit.deposit(current,read(d^2)[1]))
    projections={k:r.freeze(x)for k,x in donors.items()}
    endpoints=dict(brief=(early._replace(intent=donors["erase"]),pulse),
         continuous=(origin,None),carry=(pause,prefix))
    for name,x in donors.items():endpoints[name]=(pause._replace(intent=x),prefix)
    arms={}
    for name in reversed(ARMS) if reverse else ARMS:
        s,log=endpoints[name]
        arms[name]=finish(kit,s,log,name=="continuous")
    assert arms["continuous"]==arms["carry"]
    for name in ARMS:
        for left,right in zip(arms["carry"]["ids"],arms[name]["ids"],strict=True):
            length=4 if name=="brief"else 24
            assert left[:length]==right[:length]
    return dict(start=code(origin),held=r.freeze(pause.intent),donors=projections,checkpoint=code(pause),
            at24=int(pause.voice.alive.sum()),arms=arms)


@torch.inference_mode()
def run(h,a,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and a in source.FAMILIES and i in (1,2,3)
    assert not sys.flags.optimize and sys.flags.isolated and phase in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rev=phase=="replay"
    root=h/("v2foreplan"+a+str(i))
    wait=lambda:room.wait_disk(h)
    wait()
    if phase=="exam":root.mkdir(exist_ok=True)
    t=monotonic()
    kit,sight,exam,proof=initialise(h,a,i)
    proof["groups"]={}
    for index in reversed(PANEL)if rev else PANEL:
        wait()
        name="%s_%d"%index
        file=root/(name+".npz")if phase!="sample" else None
        if phase=="sample":
            # Compare the repeated and deposited impulses on the first panel.
            check=freeze(kit,sight,exam,*index,None,False)
            print("smoke",a,i,check["at24"],kit[0].ticks,round(monotonic()-t,2),flush=True)
            return
        result=freeze(kit,sight,exam,*index,file,rev)
        result["snapshot"]=w.digest(file)
        proof["groups"][name]=keep(root/(name+".json"),result,rev)
        print(a,i,phase,name,kit[0].ticks,round(monotonic()-t,2),flush=True)
    assert w.flat(kit[0].net)==proof["author"]and w.flat(kit[1])==proof["reader"]and w.flat(kit[2])==proof["current"]
    if rev:assert w.read(root/"exam.json")["proof"]==proof
    path=root/(phase+".json")
    if path.exists():assert w.read(path)["proof"]==proof
    else:w.write(path,dict(proof=proof,seconds=monotonic()-t,ticks=kit[0].ticks))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
