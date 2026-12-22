"""FACINGPAGE. Fixed writer, fixed order of views, train only a reading contact and a pre-view gate."""
from pathlib import Path
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import time
import sys
from shutil import disk_usage
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglass_run as prior
import chaptermark_run as inventory
import facingpage_cases as task
import facingpage_cell as cell
from storyglass_run import parent,read,signature,digest
from chaptermark_run import keep
from facingpage_cases import N,PANEL,ASK,PARENTS,QUOTE,GATE

LOCK="1344177ec1643e8915a9c8a84473eaf494dda75c58013953d7ae7949d0b53dc1"
FILES=tuple(sorted(set((*prior.CODE,"chaptermark_cases","chaptermark_run","facingpage_cases",
       "facingpage_cell","facingpage_run","bookplate_cases","bookplate_world","bookplate_cell",
       "foldback_run","keyway_cell","inset_cell","wholeword_cell","resonance_cell","refrain_run"))))
ORDER=tuple((panel,d,k) for panel in PANEL for d in (0,1) for k in ASK)


def folder(h,a,i):
    return h/("v2facingpage"+a+str(i))


def config(h,a,i,get=read):
    assert a in PARENTS and i in (1,2,3) and task.lock()==LOCK and not sys.flags.optimize
    old=parent.folder(h,a,i,"open")
    cfg=get(old/"settings.json")
    fresh=parent.design(h,a,i,"open",get)
    assert cfg==fresh and get(old/"restart.json")==parent.proof(old)
    p=inventory.folder(h,a,i,"open")
    assert get(p/"settings.json")==inventory.config(h,a,i,"open",get)
    x=get(p/"result.json")
    assert x==inventory.result(p,x["pairs"]) and get(p/"restart.json")==inventory.proof(p,x)
    return dict(writer=a,seed=i,course="open",lock=LOCK,source=digest(old/"restart.json"),
         setup=digest(old/"settings.json"),census=digest(p/"restart.json"),tickets=digest(p/"result.json"),
         writer_weights=cfg["weights"],eye=cfg["paper"],order=signature(ORDER),training=task.SEED+i,
         device="cpu",threads=1,settings=cell.seal(),software=str(torch.__version__),numpy=str(np.__version__),
         code={n:digest(Path(__file__).with_name(n+".py")) for n in FILES})


def render(text):
    # The simulator owns the line wrapping. Never look for any cue here.
    raw="".join(c if 32<=ord(c)<127 else " " for c in text)
    return [raw[j:j+cell.PANES] for j in range(0,len(raw),cell.PANES)] or [""]


class Sweep:
    """Memoise deterministic measurement of each fixed panel. No question or target argument."""
    def __init__(self,active,docs):
        self.writer,self.light,self.tiles=active
        self.docs=docs
        self.memo={}
        self.info={}

    def measure(self,d,j,mode):
        index=(d,j,mode)
        if index not in self.memo:
            if mode=="blank":
                frames=[""]
            else:
                assert mode in ("whole","opening")
                sequence=render(task.survey.text(self.docs[d][j]))
                frames=sequence[:1] if mode=="opening" else sequence
            views=[]
            missing=errors=0
            hashes=[]
            for frame in frames:
                seen=parent.base.library.observation(self.light,self.tiles,j,frame)
                if seen is None:
                    missing+=1
                    seen=cell.ascii_light(" ")
                errors+=int(not np.array_equal(seen,cell.ascii_light(frame)))
                views.append(seen)
                hashes.append(signature(seen.tolist()))
            self.memo[index]=list(cell.scan(self.writer.pins,views))
            self.info[index]=dict(frames=len(frames),missing=missing,errors=errors,
                         written=sum(map(len,frames)),received=sum(map(len,views)),
                         pictures=signature(frames),currents=signature(hashes))
        return self.memo[index]


def records(h,a,i,panel,docs):
    prompts,counts=task.extract(panel,docs)
    base=inventory.folder(h,a,i,"open")
    assert counts==[z for z in read(base/"result.json")["pairs"] if z["panel"]==panel]
    return prompts


def lessons(h,a,i,world):
    examples=[]
    counts=[]
    for panel in task.DEV:
        docs=read(inventory.source(h,a,i,"open")/(panel+".private"))
        prompts=records(h,a,i,panel,docs)
        display=Sweep(world,docs)
        for d in (0,1):
            for k in QUOTE:
                found=ignored=0
                for j,(question,_,spots,available,_) in enumerate(prompts[k]):
                    if not available:
                        continue
                    x=display.measure(d,j,"whole")
                    point=cell.example(x,cell.question(question),spots[d])
                    if point is None:
                        ignored+=1
                    else:
                        examples.append(point)
                        found+=1
                counts.append(dict(panel=panel,draw=d,kind=k,used=found,missing=ignored))
    return dict(counts=counts,**cell.learn(examples,task.SEED+i))


def contact(writer,stage,queries,active,show,coef,alphabet,release=False,twist=False):
    # No cue placement, page location or task label is supplied.
    word=np.zeros((len(queries),cell.DIGITS,cell.LINES),np.float32)
    details=[]
    for j,q in enumerate(queries):
        detail=None
        if active[j]:
            clue=cell.question(q)
            pulse=show(j)
            v,detail=cell.evidence(pulse,clue[::-1] if twist else clue,coef,alphabet)
            word[j]=v
        details.append(detail)
    return cell.connect(writer,stage,word,active,release),details


@torch.no_grad()
def ask(active,archive,display,d,queries,fit,w):
    """Solver boundary. Receives ordinary question strings and the saved body."""
    writer=active[0]
    state=archive
    key=parent.src.key(state)
    x,stage=writer.proposed(state[1],queries)
    snapshot=cell.snapshot(x,stage)
    threshold=cell.select(snapshot,w) if w is not None else {}
    assert not threshold or all(np.isfinite(z).all() for z in threshold.values())
    initial=parent.fingerprint(stage[1])
    alphabet=cell.signs().numpy()
    on=torch.ones(N,dtype=torch.bool)
    off=~on
    weights=np.array(fit["learned"])
    answers={}
    probes={}
    proof={}
    def output(label,ready):
        answers[label],z=parent.base.decode_batch(writer,ready,writer.port.mask,None,task.LIMIT,True)
        proof[label]=parent.fingerprint(z)
        assert initial==parent.fingerprint(stage[1])
    def inspect(label,allow,view="whole",peer=False,coef=weights,release=False,twist=False):
        granted=[]
        def show(j):
            granted.append(j)
            return display.measure(1-d if peer else d,j,view)
        sample,probe=contact(writer,stage,queries,allow,show,coef,alphabet,release,twist)
        assert granted==torch.nonzero(allow).flatten().tolist()
        output(label,sample)
        probes[label]=probe
    if w is not None:
        allowed=torch.from_numpy(threshold["choice"]>0.)
        # This decision and response precede every examiner arm.
        inspect("choice",allowed)
        inspect("denied",off)
        inspect("redirect",allowed,peer=True)
    output("direct",writer.admit(stage,off,None))
    inspect("sweep",on)
    if w is not None:
        inspect("opposite",on,peer=True)
        inspect("blank",on,view="blank")
        inspect("opening",on,view="opening")
        inspect("scramble",on,coef=np.array(fit["scramble"]))
        inspect("twist",on,twist=True)
        inspect("release",on,release=True)
        assert answers["direct"]==answers["blank"]==answers["denied"]
        for name in ("choice","redirect"):
            whole="sweep" if name=="choice" else "opposite"
            assert answers[name]==[answers[whole if yes else "direct"][j] for j,yes in enumerate(allowed)]
        # Only the gate differs in these counterfactuals. Use the verified two endpoints.
        for name in GATE[1:]:
            answers[name]=[answers["sweep" if yes else "direct"][j] for j,yes in enumerate(threshold[name]>0.)]
        assert set(answers)==set(task.ALL)
    assert key==parent.src.key(state)
    return answers,snapshot,threshold,probes,dict(before=key,prepared=initial,after=proof)


def measure(active,archive,display,panel,d,k,items,fit,w):
    state,_,old=archive
    queries=[u[0] for u in items]
    answers,x,s,extra,proof=ask(active,state,display,d,queries,fit,w)
    if k in task.OLD:
        assert answers["direct"]==old[k]["answers"]["direct"]
    trials=[]
    samples=[]
    for j,item in enumerate(items):
        label=item[1][d]
        if w is None:
            if item[3]:
                change=task.exact(answers["sweep"][j],label)-task.exact(answers["direct"][j],label)
                samples.append(dict(j=j,pre=x[j].tolist(),gain=change))
        else:
            info=display.info
            row={name:int(value[j]>0) for name,value in s.items()}
            row.update({"gate_"+name:float(value[j]) for name,value in s.items()})
            row.update(views_self=info[d,j,"whole"]["frames"],views_peer=info[1-d,j,"whole"]["frames"],
                       hidden=signature(x[j].tolist()))
            facts={key:u[j] for key,u in extra.items() if u[j] is not None}
            trials.append(task.entry(panel,d,k,j,item,answers,row,facts))
    measured=[dict(draw=t,j=j,kind=view,**data) for (t,j,view),data in sorted(display.info.items())
              if view=="whole" or t==d]
    return dict(rows=trials,examples=samples,proof=proof,panes=measured,outputs=signature(answers))


def destination(p,order):
    panel,d,k=order
    return p/(panel+str(d)+"_"+k+".json")


def verify(p,order,seal,contact_fit,gate_fit,get=read):
    x=get(destination(p,order))
    assert x["seal"]==seal and x["sequence"]==list(order) and x["read"]==contact_fit and x["gate"]==gate_fit
    assert x["proof"]==signature(x["obs"])
    z=x["obs"]
    if gate_fit:
        assert len(z["rows"])==N and not z["examples"]
        for j,t in enumerate(z["rows"]):
            b=t["row"]
            assert (b["panel"],b["draw"],b["kind"],b["j"])==(*order,j)
            assert set(t["scores"])==set(task.ALL)
            assert t["scores"]["blank"]==t["scores"]["denied"]==t["scores"]["direct"]
    else:
        assert not z["rows"] and len(z["examples"])<=N
    return z


def receipt(p):
    return dict(origin=digest(p/"result.json"),repeated=len(ORDER),decisions=2*N*len(ASK)*2,
                trained=digest(p/"contact.json"),choice=digest(p/"choice.json"))


def finish(p,rows):
    return dict(settings=digest(p/"settings.json"),parts=[digest(destination(p,t)) for t in ORDER],
            fit=digest(p/"contact.json"),gate=digest(p/"choice.json"),**task.finish(rows))


def run(h,a,i,phase):
    assert phase in ("pilot","fit","all","again") and sys.flags.isolated and not sys.flags.optimize
    assert disk_usage(h).free>=15000000000
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i)
    again=phase=="again"
    if again:
        assert (p/"result.json").exists()
    p.mkdir(exist_ok=True)
    cfg=config(h,a,i)
    keep(p/"settings.json",cfg)
    seal=digest(p/"settings.json")
    old=parent.folder(h,a,i,"open")
    active=parent.load(h,a,i,"open",read(old/"settings.json"))
    if again or not (p/"contact.json").is_file():
        fit=lessons(h,a,i,active)
        keep(p/"contact.json",dict(fit=fit,setup=seal))
    contact_fit=digest(p/"contact.json")
    c=read(p/"contact.json")
    assert c["setup"]==seal
    fit=c["fit"]
    print(a,i,phase,"fitted",fit["rows"],fit["trace"][-1],flush=True)
    samples=[]
    results=[]
    w=None
    gate=""
    previous=None
    with torch.inference_mode():
        for panel,d,k in ORDER:
            if panel==task.HELD[0] and w is None:
                w=cell.learn_gate(samples,task.SEED+i)
                keep(p/"choice.json",dict(seal=seal,read=contact_fit,source=signature(samples),weights=w,
                     n=len(samples),won=sum(t["gain"]>0 for t in samples),lost=sum(t["gain"]<0 for t in samples)))
                gate=digest(p/"choice.json")
                if phase=="fit":
                    return
            order=panel,d,k
            loc=destination(p,order)
            if again or not loc.is_file():
                if again:
                    assert loc.exists()
                if previous!=(panel,d):
                    archive=prior.roots(h,a,i,"open",panel,d)
                    display=Sweep(active,archive[1])
                    test=records(h,a,i,panel,archive[1])
                    previous=(panel,d)
                start=time.monotonic()
                z=measure(active,archive,display,panel,d,k,test[k],fit,w)
                if again:
                    assert z==verify(p,order,seal,contact_fit,gate)
                else:
                    keep(loc,dict(sequence=list(order),seal=seal,read=contact_fit,gate=gate,
                            elapsed=time.monotonic()-start,proof=signature(z),obs=z))
            out=verify(p,order,seal,contact_fit,gate)
            samples.extend(out["examples"])
            results.extend(out["rows"])
            if k==ASK[-1]:
                print(panel,d,len(samples),len(results),flush=True)
                if phase=="pilot":
                    return
    keep(p/"result.json",finish(p,results))
    if again:
        keep(p/"restart.json",receipt(p))
    print(a,i,phase,read(p/"result.json")["decision"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
