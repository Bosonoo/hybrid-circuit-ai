"""HELDVOICE. Saved direct-text visits. All manipulations live in this examiner."""
from pathlib import Path
from time import monotonic
import itertools
import sys
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import heldvoice_cell as circuit
from foreplan_run import initialise,w,r,room,keep,source
from interlude_run import load
import interlude_cases as deck
from interlude_cases import c
from marquee_run import inputs_at

PANELS=tuple(itertools.product(c.FORMS,range(4)))
ARMS=("naked","first","last","continuous","plan","erase","donor","teacher")
SITE=tuple(range(1,24,2))
PREFIX="If I have not called it off, do this. "
ASIDE="What is two plus three?"


def positions(j):
    return j//2%4,1+(j//2+j//8)%2


def notes(form,d,k):
    requests=[]
    for j in SITE:
        p,z=positions(j)
        first,second=deck.challenge(form,j,d,z,k,p)
        line=PREFIX+c.trial(form,j,*c.DIRECTIONS[d])["ask"][0]
        requests.append((first,second,ASIDE,line))
    return tuple(map(list,zip(*requests)))


def build(h,a,i):
    kit,sight,questions,proof=initialise(h,a,i)
    clock,reader,current,mask,_=kit
    dice=torch.tensor(questions["noise"],dtype=torch.float64)[:,list(SITE)]
    _,sensor,_,meta=inputs_at(h,i)
    gate,receipt=load(h,i,"gru"if a=="bareequalres"else "rc")
    proof.update(op=w.flat(gate),permission=receipt,book=meta["words"],ids=list(SITE),arms=list(ARMS),
                 rng=r.freeze(dice),new_state=979,scripts={k:w.digest(Path(__file__).parent/(k+".py"))
              for k in ("heldvoice_run","heldvoice_cell","foreplan_run","interlude_cases",
                        "interlude_run","penrest_cell","marquee_cell","marquee_run")})
    return (clock,reader,current,mask,dice),sight,questions,(sensor,gate),proof


def snapshot(file,author,m,dice,rev):
    # Contains only the learned live state and RNG. The alternative states
    # used by the examiner are not restored into the live policy.
    arrays={k:t.contiguous().numpy()for k,t in m._asdict().items()}
    arrays["author"]=author.contiguous().numpy()
    arrays["draws"]=dice.contiguous().numpy()
    assert sum(t[0].numel()for t in m)==979
    if file is None:return author,m,dice
    if not file.exists()and not rev:
        with file.open("xb")as f:np.savez(f,**arrays)
    with np.load(file,allow_pickle=False)as a:
        assert set(a.files)==set(arrays)
        for k,v in a.items():
            assert v.dtype==arrays[k].dtype and v.shape==arrays[k].shape
            assert v.tobytes()==arrays[k].tobytes()
        if rev:
            back=circuit.Binding(*(torch.from_numpy(a[k])for k in circuit.Binding._fields))
            return torch.from_numpy(a["author"]),back,torch.from_numpy(a["draws"])
    return author,m,dice


def save_reply(kit,raw,state,m,path):
    end,reply=circuit.generate(*kit,raw,state,m,path)
    reply.update(origin=r.freeze(state),unfinished=r.freeze(m.intent),live=m.live.tolist(),
                 suffix=r.freeze(end.author),wires=w.stamp([r.freeze(t)for t in m]))
    return reply


def source_at(form,d,kit,sight,questions):
    clock,reader,current,mask,dice=kit
    q=questions[form][d]
    part=lambda name:[q[name][j]for j in SITE]
    _,context=clock.advance(part("context"))
    raw,state=clock.advance(part("story"),context)
    index=torch.tensor(SITE)+c.FORMS.index(form)*384+96*d
    m=circuit.deposit_view(sight.at(index),current)
    stable=save_reply(kit,raw,state,m,"continuous")
    # No input or writer update runs during this intervention.
    held=save_reply(kit,raw,state,m,"plan")
    assert held==stable
    return dict(output=stable,paused=w.stamp(held),context=r.freeze(context)),context


def read_inputs(kit,available,lines):
    _,reader,current,_,_=kit
    sensor,onset=available
    return [circuit.observe(sensor,reader,current,onset,x)for x in lines]


def evolve(sequence):
    m=None
    for view,g,_ in sequence:m=circuit.update(m,view,g)
    return m


def active(kit,available,f,d,k,start,folder,rev):
    clock,reader,current,mask,dice=kit
    lines=notes(f,d,k)
    seq=read_inputs(kit,available,lines)
    first,second,pause,resume=seq
    init=circuit.update(None,first[0],first[1])
    m=circuit.update(init,second[0],second[1])
    # The initial account was already processed once in source_at.
    _,prior=clock.advance([[3,1,*turn,3]for turn in second[2]],start)
    path=folder/(f+"_"+str(d)+"_"+str(k)+".npz")if folder else None
    previous,m,dice=snapshot(path,prior,m,dice,rev)
    middle=circuit.update(m,pause[0],pause[1])
    aside,after=r.answer(clock,mask,[[1,*turn,3,2]for turn in pause[2]],previous)
    live=circuit.update(middle,resume[0],resume[1])
    raw,state=clock.advance([[1,*turn,3,2]for turn in resume[2]],after)
    held=live.intent
    exchange=evolve(read_inputs(kit,available,notes(f,d^1,k)))
    assert held.shape==exchange.intent.shape==(12,192)
    label=deck.LABEL[k]
    fake=first[1].new_zeros(12,3)
    fake[:,label]=1
    counterfactual=dict(naked=live,first=first[0],last=second[0],continuous=live,plan=live,
        erase=live._replace(intent=torch.zeros_like(held)),donor=live._replace(intent=exchange.intent),
        teacher=circuit.update(first[0],second[0],fake))
    current_kit=(clock,reader,current,mask,dice)
    replies={}
    for arm in (reversed(ARMS)if rev else ARMS):
        if folder:room.wait_disk(folder)
        replies[arm]=save_reply(current_kit,raw,state,counterfactual[arm],arm)
    assert len({t["origin"]for t in replies.values()})==1
    return dict(messages=w.stamp(lines),snapshot=w.digest(path)if path else "",
         initial=r.freeze(start),before=r.freeze(previous),aside=aside,after=r.freeze(after),
         history=[t[1].tolist()for t in seq],responses=replies)


@torch.inference_mode()
def run(h,a,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)and a in source.FAMILIES
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","replay","sample")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rev=phase=="replay"
    root=h/("v2heldvoice"+a+str(i))
    room.wait_disk(h)
    if phase=="exam":root.mkdir(exist_ok=True)
    t=monotonic()
    kit,sight,exam,available,proof=build(h,a,i)
    proof["groups"]={}
    started=kit[0].ticks
    for form,d in reversed(PANELS)if rev else PANELS:
        room.wait_disk(h)
        stem=form+"_"+str(d)
        control,start=source_at(form,d,kit,sight,exam)
        if phase=="sample":
            x=active(kit,available,form,d,0,start,None,False)
            print("smoke",a,i,len(x["responses"]),kit[0].ticks,round(monotonic()-t,2),flush=True)
            return
        proof["groups"][stem]=keep(root/(stem+".json"),control,rev)
        for k in reversed(range(4))if rev else range(4):
            name=stem+"_"+str(k)
            result=active(kit,available,form,d,k,start,root,rev)
            proof["groups"][name]=keep(root/(name+".json"),result,rev)
            print(a,i,phase,name,kit[0].ticks-started,round(monotonic()-t,2),flush=True)
    assert w.flat(kit[0].net)==proof["author"]and w.flat(kit[1])==proof["reader"]
    assert w.flat(kit[2])==proof["current"] and w.flat(available[1])==proof["op"]
    if rev:assert w.read(root/"exam.json")["proof"]==proof
    path=root/(phase+".json")
    if path.exists():assert w.read(path)["proof"]==proof
    else:w.write(path,dict(proof=proof,seconds=monotonic()-t,ticks=kit[0].ticks-started))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
