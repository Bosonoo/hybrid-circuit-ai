"""Open-ended single-answer trials. Answers and entire response traces stay private."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,signature,store,trace_tensor
from quarters_train import restore_model
from quarters_cases import ROUTES,PLANS,BRANCHES,LIMIT,KEYS,held,history,turn,exam
from quarters_cell import permission
from book_pledge import speakers
from galley_run import replay,state_distance
from freshink_run import previous
from refrain_run import decode_batch
from satchel_run import contacts
from rollcall_cases import QUESTIONS,FILLER,inputs
from rollcall_run import DECKS


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
        ("quarters_run","quarters_cell","quarters_train","quarters_cases","galley_run",
         "freshink_run","spindle_old","rollcall_cases","rollcall_run","satchel_run",
         "refrain_run","refrain_cases","carry_run","galley_measure")}


def erased(state):
    links,who=state[-2]
    return state[:-2]+((torch.zeros_like(links),who),state[-1])


def stamp(state):
    h=sha256()
    for row in state:
        for z in row:
            trace_tensor(h,z)
    return h.hexdigest()


def gather(reader,port,site):
    deck=list(held())
    groups={"live":[],"erased":[]}
    proof=sha256()
    rolling=sha256()
    use=torch.zeros(4,dtype=torch.float64)
    fully=torch.zeros_like(use)
    total=0
    contrast=0.
    pulse=[]
    for j in range(0,len(deck),12):
        block=deck[j:j+12]
        codes=[history(reader.codec,r) for r in block]
        hook=None
        pulse.clear()
        if hasattr(reader.net,"bank"):
            hook=reader.net.bank.enable.register_forward_hook(lambda m,v,r:pulse.append(r.detach()))
        _,s=reader.advance(codes)
        if hook is not None:
            hook.remove()
            assert len(pulse)==1
            limit=permission(pulse[0],reader.net.bank.route,reader.net.bank.cut)
        width=max(map(len,codes))
        tokens=torch.tensor([[0]*(width-len(row))+row for row in codes])
        active=(tokens>=8)&(speakers(tokens,torch.zeros(12,1))>0)
        if hook is None:
            limit=torch.ones(12,width,4)
        use+=limit[active].double().sum(0)
        fully+=(limit[active]==1.).double().sum(0)
        total+=int(active.sum())
        for v in s[-1]:
            trace_tensor(rolling,v)
        for pair in s:
            for v in pair:
                contrast=max(contrast,float((v[::4]-v[3::4]).abs().max()))
        assert contrast<1.e-5
        before=stamp(s)
        clone=replay(s)
        assert state_distance(s,clone)==0 and stamp(clone)==before
        proof.update(before.encode())
        questions=[turn(reader.codec,d) for d in block]
        def ask(saved):
            start=reader.advance(questions,saved)
            return decode_batch(reader,start,port.mask,None,LIMIT,True)
        a,end=ask(s)
        b,again=ask(clone)
        assert a==b and state_distance(end,again)==0 and before==stamp(s)==stamp(clone)
        c,_=ask(erased(s))
        groups["live"].extend(a)
        groups["erased"].extend(c)
    return groups,dict(before=proof.hexdigest(),rolling=rolling.hexdigest(),restart=True,
             repeated=len(deck),contrast=contrast,writes=total,mean=(use/total).tolist(),
             full=(fully/total).tolist(),site=site)


def replay_questions(reader,port,pool):
    groups={}
    for deck in DECKS:
        for k in KEYS:
            rows=inputs(pool,deck,k)
            _,given=reader.advance([[0,1,*reader.tokens(z["text"]),3] for z in rows])
            _,late=contacts(reader,[1,*reader.tokens(FILLER),3],given)
            for form,ask in enumerate(QUESTIONS[KEYS.index(k)]):
                q=[1,*reader.tokens(ask),3,2]
                for mode,previous_state in (("now",given),("user",late),("reset",reader.net.initial(12))):
                    start=contacts(reader,q,previous_state)
                    out,_=decode_batch(reader,start,port.mask,None,LIMIT,True)
                    groups[deck+"_"+k+str(form)+"_"+mode]=out
    return groups


def retain_private(folder,name,cfg,doc,seconds,metadata):
    raw=json.dumps(doc,separators=(",",":"),sort_keys=True,allow_nan=False).encode()
    p=folder/(name+".private")
    if p.exists():
        assert p.read_bytes()==raw
    else:
        with p.open("xb") as f:
            f.write(raw)
    store(folder/(name+".json"),dict(settings=signature(cfg),private=sha256(raw).hexdigest(),
          seconds=seconds,detail=metadata))


@torch.inference_mode()
def run(root,route,seed,portion):
    reader,port,proof=restore_model(root,seed,route)
    folder=root/("v2quarters"+route+str(seed))
    folder.mkdir(exist_ok=True)
    pooldoc=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    cfg=dict(arm=route,seed=seed,origin=proof,code=source(),test=exam(),pool=pooldoc["items"],
             limit=LIMIT,cut=route=="near",cpu=True)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    for site in (("main","cut") if route=="near" else ("main",)):
        if portion=="previous" or (folder/(site+".json")).exists():
            continue
        if route=="near":
            reader.net.bank.cut=site=="cut"
        t=time.monotonic()
        doc,meta=gather(reader,port,site)
        dt=time.monotonic()-t
        retain_private(folder,site,cfg,doc,dt,meta)
        print(route,seed,site,meta["repeated"],[round(v,3) for v in meta["mean"]],round(dt,2),flush=True)
    if route=="near":
        reader.net.bank.cut=False
    if portion=="main":
        return
    if not (folder/"questions.json").exists():
        t=time.monotonic()
        res=replay_questions(reader,port,pooldoc["pool"])
        dt=time.monotonic()-t
        retain_private(folder,"questions",cfg,res,dt,dict(pool=pooldoc["items"],n=len(res)))
        print(route,seed,"earlier names and controls",len(res),round(dt,2),flush=True)
    if route!="parent":
        previous(root,folder,reader,"balladlarge"+str(seed),"once",proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("route",choices=PLANS)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    cli.add_argument("--portion",choices=("main","previous","all"),default="all")
    a=cli.parse_args()
    run(a.root,a.route,a.seed,a.portion)
