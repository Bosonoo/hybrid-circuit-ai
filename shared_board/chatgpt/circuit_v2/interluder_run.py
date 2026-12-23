"""INTERLUDER. Change only the practice language of INTERLUDE."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import interlude_run as old
import interluder_cases as extra
import interluder_course as teach
from interlude_run import cases,basis,w,room,freeze,scores,STEPS,CHUNK,RATE,keep,cues
from penrestr_run import fit


def fkeys():
    return dict(old.fkeys(),**{k:w.digest(Path(__file__).parent/(k+".py"))for k in
             ("interluder_course","interluder_run","interluder_cases","penrestr_run")})


def prepare(h,i,tiny=False):
    alpha=h/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(alpha))
    def encode(q):return [x+8 for x in tok.encode(q).ids]
    base=cases.practice(i)
    original,exam,items,proof=old.prepare(h,i)
    (x,y)=original
    directory=h/("v2interlude"+str(i))
    p=w.read(directory/"replay.json")["proof"]
    assert old.fkeys()==p["files"] and proof==p["proofs"]
    assert items==w.read(directory/"cases.json")
    seen={}
    epochs=[]
    batch=[]
    for n in range(1 if tiny else STEPS):
        varied=list(teach.epoch(base,i,n))
        assert len(varied)==4352 and y.tolist()==[v for _,v in varied]
        codes=[encode(q)for q,_ in varied]
        kept=sum(a==b for a,b in zip(base,varied))
        assert kept==1280
        for code,(s,label) in zip(codes,varied):
            assert seen.setdefault(tuple(code),label)==label
        tensor=basis.padded(codes)
        batch.append(tensor)
        epochs.append(dict(epoch=n+1,kept=kept,unique=len(set(map(tuple,codes))),practice=w.stamp(varied),
                      inputs=freeze(tensor),pieces=sum(map(len,codes)),padded=tensor.size(1)))
    docs=[]
    fresh=[]
    for f,j,d,e,k,q,y1 in extra.trials():
        c=encode(q)
        docs.append(dict(msg=len(docs),form=f,j=j,d=d,pattern=e,kind=k,gold=y1,**cues(c)))
        fresh.append(c)
    orders={z["order"]for z in items["unique"]+docs}
    assert len(fresh)==6144 and len(orders)==3270+6144
    assert not {w.stamp(list(t))for t in seen}.intersection(orders)
    record=dict(epochs=epochs,source=w.digest(directory/"replay.json"),unique=len(seen),targets=freeze(y),
         original=proof,old_count=int(x.ne(0).sum())*STEPS,sets=w.stamp(epochs),inputs=w.stamp([e["inputs"]for e in epochs]))
    return (batch,y),exam,basis.padded(fresh),items,docs,record


def load(h,i,kind):
    assert kind in basis.PRESSED
    p=h/("v2interluder"+str(i))
    record=w.read(p/"exam.json")["proof"]
    assert record==w.read(p/"replay.json")["proof"] and record["seed"]==i
    assert record["files"]==fkeys()
    history=w.read(p/(kind+".json"))
    assert w.digest(p/(kind+".json"))==record["runs"][kind]
    model=basis.make(i,kind)
    assert w.flat(model)==history["practice"]["start"]
    w.load_flat(p/(kind+".f32"),model,basis.COUNT,history["practice"]["final"])
    return model.requires_grad_(False).eval(),w.digest(p/"replay.json")


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    wait=lambda:room.wait_disk(h)
    waiting=mode=="replay"
    path=h/("v2interluder"+str(i))
    orig=h/("v2interlude"+str(i))
    wait()
    if mode=="exam":path.mkdir(exist_ok=True)
    if mode=="sample":
        pair,actions,new,_,_,_=prepare(h,i,True)
        for arm in basis.PRESSED:
            model,proof=fit(i,arm,pair,True)
            check=scores(model,new[:128])
            print(arm,model.arm,basis.COUNT,len(proof["steps"]),check["logits"],check["diff"])
        return
    training,actions,fresh,decks,docs,meta=prepare(h,i)
    head=dict(seed=i,files=fkeys(),method=dict(count=basis.COUNT,epochs=STEPS,batch=CHUNK,rate=RATE,
          framework=str(torch.__version__)),proofs=meta,runs={})
    head["cases"]=keep(path/"cases.json",decks,waiting)
    head["extra"]=keep(path/"extra.json",docs,waiting)
    assert head["method"]==w.read(orig/"exam.json")["proof"]["method"]
    elapsed={}
    print("ready",i,mode,round(monotonic()-start,2),flush=True)
    for arm in reversed(basis.PRESSED)if waiting else basis.PRESSED:
        wait()
        t=monotonic()
        earlier,code=old.load(h,i,arm)
        base=w.read(orig/(arm+".json"))
        assert code==meta["source"] and base["held"]==scores(earlier,actions)
        control=scores(earlier,fresh)
        net,proof=fit(i,arm,training,False,wait)
        assert all(proof[k]==base["practice"][k] for k in ("orders","start","labels"))
        results=scores(net,actions)
        file=path/(arm+".f32")
        if not waiting and not file.exists():
            assert w.dump_flat(file,net)==proof["final"]
        assert w.digest(file)==proof["final"]
        head["runs"][arm]=keep(path/(arm+".json"),dict(practice=proof,held=results,extra=scores(net,fresh),control=control),waiting)
        elapsed[arm]=monotonic()-t
        print("fit",i,arm,len(proof["steps"]),round(elapsed[arm],2),results["logits"],results["diff"],flush=True)
    if waiting:assert w.read(path/"exam.json")["proof"]==head
    file=path/(mode+".json")
    if file.exists():assert w.read(file)["proof"]==head
    else:w.write(file,dict(proof=head,seconds=monotonic()-start,elapsed=elapsed))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
