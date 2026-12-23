"""CROSSGRAIN. Local, frozen. Measures ordinary output before examining any labels."""
from pathlib import Path
import os
import sys
from time import monotonic,sleep
from shutil import disk_usage
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossgrain_cases as tasks
import foreshadow_restore as kit
from foreshadow_restore import examiner as r,w
from foreshadow_cell import ARMS


def methods():
    return {p:w.digest(Path(__file__).resolve().with_name(p+".py"))for p in (
           "crossgrain_cases","crossgrain_run","foreshadow_restore","foreshadow_cases",
           "foreshadow_cell","foreshadow_read","foreshadow_train","incharacter_cases","seafold_wire","seafold_read")}


def place(home,i,a,device):
    return home/("v2crossgrain"+device+a+str(i))


def room(h):
    start=monotonic()
    while disk_usage(h).free<17*2**30:
        if monotonic()-start>=1200:raise RuntimeError("need headroom")
        sleep(15)


def next_batch(clock,mask,data,rolls):
    _,before=clock.advance(data["context"])
    intro=r.freeze(before)
    result,_,p,meta=r.issue(clock,mask,data["story"],before,rolls)
    record=dict(story=result,account=intro,**meta)
    for k in ("job","tool","effect"):
        record[k],_=r.answer(clock,mask,data[k],before)
    assert r.freeze(before)==intro
    return record


@torch.no_grad()
def run(h,i,a,dev,mode):
    t0=monotonic()
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert a in ARMS and i in (1,2,3) and mode in ("probe","exam","replay")
    room(h)
    parent,lesson,_,root=kit.paths(h,i)
    manifest,_=kit.train.source(parent,lesson,dev)
    path=root/("author_"+a)
    witness=w.read(path/"loaded.json")
    base=w.read(path/"exam.json")["proof"]
    assert base==w.read(path/"replay.json")["proof"]
    assert witness["checked"]==w.digest(path/"exam.json") and witness["identity"]==base["net"]
    net=r.policy(parent,root,manifest,dev,a)
    assert w.flat(net)==witness["identity"]
    clock=r.Clock(net,dev)
    symbol=h/"v2books/edition1/alphabet.json"
    assert w.digest(symbol)==w.ALPHABET
    book=w.read(parent/"queries.json")
    extra=w.read(lesson/"branches.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    dice=torch.tensor(book["noise"],dtype=torch.float64)
    assert dice.shape==(192,24) and mask.shape==(4096,)
    trials=tasks.deck(Tokenizer.from_file(str(symbol)),book,extra)
    key=place(h,i,a,dev)
    meta=dict(seed=i,arm=a,device=dev,params=witness["identity"],fit=w.digest(path/"loaded.json"),
          base=w.digest(path/"exam.json"),deck=w.stamp({tasks.tag(tag):v for tag,v in trials.items()}),
          samples=w.stamp(book["noise"]),allowed=w.stamp(book["legal"]),code=methods(),initial=clock.proof,
          version=str(torch.__version__),cases={})
    if mode=="probe":
        # Only familiar held history and identical sham. Never a rotation.
        saved=w.read(path/"common_0_0.json")
        args=clock,mask,trials[("within","common",0,0)],dice[:,:12]
        sample=next_batch(*args)
        assert sample==next_batch(*args)
        print("probe",i,a,dev,clock.ticks,round(monotonic()-t0,3),
             [sum(x==y for x,y in zip(sample[k]["ids"],saved[k]["ids"]))for k in tasks.root.BRANCHES],flush=True)
        return
    key.mkdir(exist_ok=True)
    reverse=mode=="replay"
    start=monotonic()
    for n,index in enumerate(reversed(tasks.INDEX) if reverse else tasks.INDEX):
        room(h)
        g=index[-1]
        result=next_batch(clock,mask,trials[index],dice[:,g*12:g*12+12])
        tag=tasks.tag(index)
        f=key/(tag+".json")
        if reverse or f.exists():assert w.read(f)==result
        else:w.write(f,result)
        meta["cases"][tag]=w.digest(f)
        if n%12==0:print(mode,i,a,n,clock.ticks,round(monotonic()-start,2),flush=True)
    assert w.flat(net)==witness["identity"]
    meta["ticks"]=clock.ticks
    if reverse:assert w.read(key/"exam.json")["proof"]==meta
    p=key/(mode+".json")
    if p.exists():assert w.read(p)["proof"]==meta
    else:w.write(p,dict(proof=meta,ready=start-t0,elapsed=monotonic()-start,
         memory=torch.cuda.max_memory_allocated()if dev=="cuda"else 0))
    print("done",mode,i,a,clock.ticks,round(monotonic()-t0,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
