"""INTERLUDE. Learn keep, replace and revoke on directly received pieces.

One three-way current, shared across every turn. This diagnostic separates
the choice of operation from its effect on an unfinished story.
"""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import interlude_cases as cases
from penrest_run import basis,w,freeze,room,fit,keep,cues,STEPS,CHUNK,RATE


def fkeys():
    return {k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in
            ("interlude_cases","interlude_run","penrest_run","penrest_cell","incharacter_cases",
             "incharacter_lesson","seafold_read","seafold_wire","marquee_run")}


def prepare(h,i):
    file=h/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(file))
    def encode(x):return [k+8 for k in tok.encode(x).ids]
    course=cases.practice(i)
    pieces=[encode(s)for s,y in course]
    target=torch.tensor([y for _,y in course])
    train=basis.padded(pieces)
    seen={tuple(z)for z in pieces}
    assert len(seen)==4232 and len(pieces)==4352
    key={}
    seq=[]
    events=[]
    unique=[]
    for item,x,y in cases.messages():
        f,j,d,v,p,k=item
        if x not in key:
            code=encode(x)
            assert tuple(code)not in seen
            key[x]=len(seq)
            seq.append(code)
            unique.append(dict(msg=key[x],gold=y,**cues(code)))
        n=key[x]
        assert unique[n]["gold"]==y
        events.append(dict(form=f,j=j,d=d,edit=v,pattern=p,kind=k,msg=n))
    assert len(seq)==3270==len(set(map(tuple,seq))) and len(events)==9414
    exam=basis.padded(seq)
    return (train,target),exam,dict(unique=unique,turns=events),dict(
        practice=w.stamp(course),rows=len(pieces),distinct=len(seen),text=w.digest(file),
        inputs=freeze(train),targets=freeze(target),held=freeze(exam),words=cases.summary())


@torch.no_grad()
def scores(net,batch):
    outputs=[]
    gap=peak=0.
    changes=0
    for x in batch.split(64):
        closed=net(x)
        single=net(x,True)
        assert torch.isfinite(closed).all()and torch.isfinite(single).all()
        gap=max(gap,float((closed-single).abs().max()))
        changes+=int((single.argmax(1)!=closed.argmax(1)).sum())
        a,b=single.softmax(1),closed.softmax(1)
        peak=max(peak,float((a-b).abs().max()))
        outputs.extend(a.tolist())
    return dict(outputs=outputs,logits=gap,delta=peak,diff=changes)


def load(h,i,kind):
    assert kind in basis.PRESSED
    p=h/("v2interlude"+str(i))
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
    path=h/("v2interlude"+str(i))
    wait()
    if mode=="exam":path.mkdir(exist_ok=True)
    if mode=="sample":
        prepare(h,i)
        tokens=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
        course=cases.practice(i)
        pair=(basis.padded([[k+8 for k in tokens.encode(q).ids]for q,_ in course]),
                  torch.tensor([y for _,y in course]))
        for arm in basis.PRESSED:
            model,proof=fit(i,arm,pair,True)
            check=scores(model,pair[0][:128])
            print(arm,model.arm,basis.COUNT,len(proof["steps"]),check["logits"],check["diff"])
        return
    training,actions,decks,meta=prepare(h,i)
    head=dict(seed=i,files=fkeys(),method=dict(count=basis.COUNT,epochs=STEPS,batch=CHUNK,rate=RATE,
          framework=str(torch.__version__)),proofs=meta,runs={})
    head["cases"]=keep(path/"cases.json",decks,waiting)
    elapsed={}
    print("ready",i,mode,round(monotonic()-start,2),flush=True)
    for arm in reversed(basis.PRESSED)if waiting else basis.PRESSED:
        wait()
        t=monotonic()
        net,proof=fit(i,arm,training,False,wait)
        results=scores(net,actions)
        file=path/(arm+".f32")
        if not waiting and not file.exists():
            assert w.dump_flat(file,net)==proof["final"]
        assert w.digest(file)==proof["final"]
        head["runs"][arm]=keep(path/(arm+".json"),dict(practice=proof,held=results),waiting)
        elapsed[arm]=monotonic()-t
        print("fit",i,arm,len(proof["steps"]),round(elapsed[arm],2),results["logits"],results["diff"],flush=True)
    if waiting:assert w.read(path/"exam.json")["proof"]==head
    file=path/(mode+".json")
    if file.exists():assert w.read(file)["proof"]==head
    else:w.write(file,dict(proof=head,seconds=monotonic()-start,elapsed=elapsed))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
