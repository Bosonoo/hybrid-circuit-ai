"""SCROLLBACKR. Same current width, change how the unknown competes."""
from pathlib import Path
from random import Random
from time import monotonic
from hashlib import sha256
import sys
import os
import numpy as np
import torch
from torch.nn.functional import cross_entropy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrollback_fit as old
from scrollback_fit import (c,parent,cues,w,weights,save,code,stamp,room,scan,build,plans,held,
                              BATCH,STEPS,RATE,check)


def files():
    return {**old.files(),"scrollbackr_fit":w.digest(Path(__file__))}


def place(h,i):
    return h/f"v2scrollbackr{i}"


class Relative(c.Compass):
    def forward(self,h,x):
        x=x.clone()
        x[:,(0,3)]=(x[:,(0,3)]>=x[:,(1,4)]).to(x.dtype)
        return super().forward(h,x)


def make(i,a):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1275108+i)
        net=Relative(a)
    assert weights(net)==weights(c.make(i,a))
    return net


def fresh():
    r=Random(372115)
    left=("The road was long and the neighbours were already outside when the stranger arrived. ",
          "A runner returned at dawn to warn the families across the water about the danger. ",
          "At home, a friend was putting coats near the steps for the journey to the other side. ",
          "They had to cross the high bridge and walk around a row of houses before reaching us. ")
    right=(" The wind was strong at the top of the hill and the waves kept growing.",
           " The whole street was awake by then. People were closing the doors as they left.",
           " Everyone followed the river back to town. They promised to stay together.")
    lines=("We heard that {name}, a {job}, had been given a {obj} near the old wall.",
           "There was a {obj} in the room. {name} the {job} had chosen it.",
           "The {job} saw the storm. While most people ran, {name} held up the {obj}.")
    for j in range(192):
        idx=12 if j%4==3 else (j-j//4)%12
        obj=cues.SUBJECTS[idx]if idx<12 else r.choice(("parcel","bag","case","stick"))
        role=r.randrange(3)*4+(-idx)%4
        body=r.choice(lines).format(name=r.choice(cues.HELD_NAMES),job=cues.facts.JOBS[role][0],obj=obj)
        text="".join(r.choices(left,k=r.randrange(5)))+body+"".join(r.choices(right,k=r.randrange(3)))
        oldtext=[r.choice(("Hello again.","Thank you.","I am here now."))for _ in range(1+j%2)]
        extra=[r.choice(("A new story.","I can do that.","Good morning."))for _ in range(r.randrange(3))]
        assert [k for k,v in enumerate(cues.SUBJECTS)if v in cues.facts.words(text)]==([idx]if idx<12 else [])
        yield oldtext[0],oldtext+[text]+extra,idx


def fit(i,kind,train,schedule,perm):
    net=make(i,kind)
    initial=sha256(weights(net)).hexdigest()
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    x,t,_,_=train
    if kind=="shuffle":
        t=t.clone()
        t[t>=0]=t[t>=0][perm]
    losses=[]
    for j,b in enumerate(schedule):
        opt.zero_grad(set_to_none=True)
        z=scan(net,x[b])
        loss=cross_entropy(z.flatten(0,1),t[b].flatten(),ignore_index=-1)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append([j+1,float(loss.detach()),float(norm)])
    return net.eval(),initial,losses


def load(h,i,a):
    root=place(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert w.read(root/"repeat.json")["proof"]==proof and proof["files"]==files()
    raw=(root/(a+".f32")).read_bytes()
    assert sha256(raw).hexdigest()==proof["models"][a]["after"]
    net=c.make(i,a)
    v=torch.from_numpy(np.frombuffer(raw,"<f4").copy())
    assert len(v)==net.n
    torch.nn.utils.vector_to_parameters(v,net.parameters())
    assert weights(net)==raw
    return net.eval().requires_grad_(False),proof


@torch.no_grad()
def recount(model,other,source,deck):
    gold=[v[-1]for v in source]
    u,v=check(other,deck,gold),check(model,deck,gold)
    x,t,seen,carry=deck
    for j,(prior,now)in enumerate(zip(u,v,strict=True)):
        route=t[j][t[j]>=0].tolist()
        mark=route[-1]
        assert mark==2 or mark==0
        top=int(seen[j,len(route)-1])if mark==2 else 12
        now.update(prior=prior,route_steps=route,leader=top)
    return v


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)and phase in ("check","fit","repeat")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    start=monotonic()
    room(h)
    root=place(h,i)
    bank,base=parent.lexicon(h,i)
    reader,prior=parent.load(h,i,"rc")
    assert prior["parent"]==base
    source=list(plans(i))
    test=list(held())
    more=list(fresh())
    assert len(source)==6144 and len(test)==len(more)==192 and len(set(s for _,b,_ in more for s in b))>190
    assert not {s for _,b,_ in more for s in b}&{s for _,b,_ in test+source for s in b}
    train=build(source,bank,reader)
    exam=build(test,bank,reader)
    extra=build(more,bank,reader)
    x,t,*_=train
    g=torch.Generator().manual_seed(1427621+i)
    schedule=torch.randint(len(t),(STEPS,BATCH),generator=g)
    perm=torch.randperm(int((t>=0).sum()),generator=g)
    ref=w.read(old.place(h,i)/"repeat.json")["proof"]
    assert ref["files"]==old.files()and ref["test"]==code(test)and ref["source"]==code(source)
    assert ref["targets"]==stamp(t.numpy())and ref["levels"]==stamp(x.numpy())
    assert ref["series"]==stamp(schedule.numpy())and ref["shuffle"]==stamp(perm.numpy())
    spec={k:v for k,v in ref.items()if k not in ("files","models")}
    spec.update(files=files(),base=w.stamp(ref),more=code(more),extra=stamp(extra[0].numpy()),models={})
    print("SCROLLBACKR",i,phase,spec["more"],flush=True)
    if phase=="check":return
    root.mkdir(exist_ok=True)
    rev=phase=="repeat"
    for kind in reversed(c.ARMS)if rev else c.ARMS:
        net,before,losses=fit(i,kind,train,schedule,perm)
        other,_=old.load(h,i,kind)
        assert before==ref["models"][kind]["before"]and net.n==other.n
        after=save(root/(kind+".f32"),weights(net),rev)
        results=recount(net,other,test,exam)
        assert [z["prior"]for z in results]==ref["models"][kind]["results"]
        unseen=recount(net,other,more,extra)
        passed=sum(x["passed"]for x in results)
        spec["models"][kind]=dict(before=before,after=after,n=net.n,loss=losses,results=results,
                                  passed=passed,fresh=unseen)
        print("route",i,phase,kind,passed,sum(r["passed"]for r in unseen),round(monotonic()-start,1),flush=True)
    name=root/(phase+".json")
    if rev:assert w.read(root/"fit.json")["proof"]==spec
    if name.exists():assert w.read(name)["proof"]==spec
    else:w.write(name,dict(proof=spec,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
