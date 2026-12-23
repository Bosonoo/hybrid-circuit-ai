"""Fit and replay PENREST. The original writer and hand remain frozen."""
from pathlib import Path
from time import monotonic
import sys
import os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import penrest_cases as cases
import penrest_cell as basis
from marquee_run import inputs_at,make,keep,canvas,room,w
from seafold_read import freeze

STEPS=16
RATE=.004
CHUNK=64
M=32


def fkeys():
    return {k:w.digest(Path(__file__).parent/(k+".py"))for k in
            ("penrest_cases","penrest_cell","penrest_run","marquee_cell","marquee_run",
              "incharacter_cases","incharacter_lesson","foldout_world","foldoutr_cell")}


def cues(ids):
    return dict(order=w.stamp(ids),bag=w.stamp(sorted(ids)),length=len(ids))


def prepare(h,i,folder,reverse):
    course=cases.practice(i)
    requests,contrast=cases.review(i)
    atlas,sensors,binary,identity=inputs_at(h,i)
    learned=make(folder,i,binary,reverse)
    def encode(x):return [k+8 for k in sensors.tokenizer.encode(x).ids]
    order=[encode(x)for x,y in course]
    assert all(order)
    used={tuple(x)for x in order}
    training=(basis.padded(order),torch.tensor([y for x,y in course]))
    panel=canvas.desk(atlas,identity["face"],175141+i)
    docs=[]
    shown=[]
    for n,(j,topic,pos,direction,_,line,truth)in enumerate(requests):
        docs.append(dict(part="author",index=j,group=topic,case=pos,item=direction,
                         pair=0,marquee=int(pos<6 if topic=="retained"else pos in (0,6,7,10,14,17)),gold=truth))
        shown.append(line)
    for n,(j,pos,side,topic,line,truth)in enumerate(contrast):
        docs.append(dict(part="contrast",index=n,group=topic,case=j,item=pos,pair=side,
                         marquee=0,gold=truth))
        shown.append(line)
    audit=[]
    for n in range(len(shown)):
        line=shown[n]
        rgb=canvas.frame(panel,line)
        observed=sensors.see(rgb,0,learned)
        assert observed is not None
        code=observed.pieces[2:-2]
        assert code==encode(line) and tuple(code) not in used
        audit.append(code)
        docs[n].update(cues(code))
    assert len(audit)==len({tuple(z)for z in audit})==2880
    assert sum(q["marquee"]for q in docs)==216
    return training,basis.padded(audit),docs,dict(eye=identity,encoded=w.stamp(audit),
        practice=w.stamp(course),rows=len(course),distinct=len(used),recipe=w.stamp(docs),
        inputs=freeze(training[0]),targets=freeze(training[1]))


def fit(i,kind,pairs,smoke=False,wait=lambda:None):
    net=basis.make(i,kind)
    x,y=pairs
    start=w.flat(net)
    noise=torch.randperm(len(y),generator=torch.Generator().manual_seed(421009+i))
    labels=y[noise]if kind=="sham"else y
    optim=torch.optim.Adam(net.parameters(),lr=RATE,fused=False,foreach=False)
    shuffle=torch.Generator().manual_seed(457301+i)
    history=[]
    orders=[]
    for epoch in range(1 if smoke else STEPS):
        wait()
        seq=torch.randperm(len(y),generator=shuffle)
        orders.append(freeze(seq))
        for b in seq.split(CHUNK):
            optim.zero_grad(set_to_none=True)
            z=net(x[b])
            loss=torch.nn.functional.cross_entropy(z,labels[b])
            loss.backward()
            norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            d=float(net.wire.weight.grad.norm())
            if len(history)==0:assert not z.detach().any()and d==0
            if len(history)==1:assert d>0
            history.append([int(len(b)),float(loss.detach()),norm,d])
            optim.step()
            if smoke and len(history)==4:break
    assert w.flat(net)!=start
    return net.requires_grad_(False).eval(),dict(orders=orders,steps=history,start=start,
                  final=w.flat(net),labels=freeze(labels))


@torch.no_grad()
def scores(model,images):
    values=[]
    gap=actgap=0.
    changes=0
    for x in images.split(M):
        u=model(x)
        v=model(x,True)
        assert torch.isfinite(u).all() and torch.isfinite(v).all()
        a,b=u.softmax(1),v.softmax(1)
        gap=max(gap,float((u-v).abs().max()))
        actgap=max(actgap,float((a-b).abs().max()))
        changes+=int((a.gt(.5)!=b.gt(.5)).sum())
        values.extend(b.tolist())
    return dict(outputs=values,logits=gap,delta=actgap,diff=changes)


def load(h,i,kind):
    assert kind in basis.PRESSED
    p=h/("v2penrest"+str(i))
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
    path=h/("v2penrest"+str(i))
    wait()
    if mode=="exam":path.mkdir(exist_ok=True)
    if mode=="sample":
        from tokenizers import Tokenizer
        tokens=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
        course=cases.practice(i)
        pair=(basis.padded([[k+8 for k in tokens.encode(q).ids]for q,_ in course]),
                  torch.tensor([y for _,y in course]))
        for arm in basis.PRESSED:
            model,proof=fit(i,arm,pair,True)
            check=scores(model,pair[0][:128])
            print(arm,model.arm,basis.COUNT,len(proof["steps"]),check["logits"],check["diff"])
        return
    training,actions,decks,meta=prepare(h,i,path,waiting)
    head=dict(seed=i,files=fkeys(),method=dict(count=basis.COUNT,epochs=STEPS,batch=CHUNK,rate=RATE,
          voltage=basis.VOLTS,framework=str(torch.__version__)),proofs=meta,runs={})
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
