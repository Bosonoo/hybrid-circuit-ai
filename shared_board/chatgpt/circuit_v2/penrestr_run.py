"""Broader response practice. Same examples per epoch, update order and label schedule."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import penrest_run as old
import penrestr_course as teach
import penrestr_cases as challenge
from penrest_run import basis,w,room,freeze,STEPS,CHUNK,RATE


def fkeys():
    more={k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in
          ("penrestr_cases","penrestr_course","penrestr_run","seafold_read","seafold_wire")}
    return dict(**old.fkeys(),**more)


def fit(i,kind,pairs,smoke=False,wait=lambda:None):
    net=basis.make(i,kind)
    inputs,y=pairs
    start=w.flat(net)
    noise=torch.randperm(len(y),generator=torch.Generator().manual_seed(421009+i))
    labels=y[noise]if kind=="sham"else y
    optim=torch.optim.Adam(net.parameters(),lr=RATE,fused=False,foreach=False)
    shuffle=torch.Generator().manual_seed(457301+i)
    history=[]
    orders=[]
    for epoch in range(1 if smoke else STEPS):
        wait()
        x=inputs[epoch]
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


def practice(h,i,tiny=False):
    alphabet=h/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(alphabet))
    material=teach.original(i)
    truth=torch.tensor([y for _,y in material])
    direct=[[k+8 for k in tok.encode(s).ids]for s,_ in material]
    details=[]
    cache={}
    batches=[]
    seen=set(map(tuple,direct))
    for j in range(1 if tiny else STEPS):
        course=list(teach.epoch(material,i,j))
        assert len(course)==len(material)==3168
        keep=sum(b==a for a,b in zip(material,course))
        assert keep==792 and [v for _,v in course]==truth.tolist()
        coded=[]
        for s,y in course:
            code=tuple(v+8 for v in tok.encode(s).ids)
            assert cache.setdefault(code,y)==y
            seen.add(code)
            coded.append(list(code))
        x=basis.padded(coded)
        batches.append(x)
        details.append(dict(epoch=j+1,practice=w.stamp(course),input=freeze(x),kept=keep,
                         unique=len(set(map(tuple,coded))),count=sum(map(len,coded)),cols=x.size(1)))
    return (batches,truth),set(w.stamp(list(q))for q in seen),dict(epochs=details,alphabet=w.digest(alphabet),
              old_count=sum(map(len,direct)),total=len(cache),targets=freeze(truth))


def prepare(h,i,folder,reverse):
    course,seen,record=practice(h,i)
    (x,y),base,docs,prior=old.prepare(h,i,folder,reverse)
    location=h/("v2penrest"+str(i))
    info=w.read(location/"exam.json")["proof"]
    assert prior==info["proofs"] and old.fkeys()==info["files"]
    assert w.digest(location/"cases.json")==info["cases"] and w.read(location/"cases.json")==docs
    assert torch.equal(y,course[1])and record["targets"]==prior["targets"]
    atlas,sensors,binary,identity=old.inputs_at(h,i)
    assert identity==prior["eye"]
    learned=old.make(folder,i,binary,True)
    panel=old.canvas.desk(atlas,identity["face"],175141+i)
    fresh=[]
    for t,j,y,style,line in challenge.extra():
        rgb=old.canvas.frame(panel,line)
        image=sensors.see(rgb,0,learned)
        assert image is not None
        code=image.pieces[2:-2]
        assert code==[k+8 for k in sensors.tokenizer.encode(line).ids]
        fresh.append(code)
        docs.append(dict(part="triple",index=len(fresh)-1,group=style,case=t,item=j,pair=y,
                         marquee=0,gold=y,**old.cues(code)))
    test={r["order"]for r in docs}
    assert len(test)==len(docs)==6768 and not test.intersection(seen)
    record.update(original=prior,earlier=w.digest(location/"replay.json"),test=w.stamp(docs),
                  images=w.stamp(fresh),all_seen=len(seen))
    return course,(base,basis.padded(fresh)),docs,record


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    wait=lambda:room.wait_disk(h)
    reverse=mode=="replay"
    path=h/("v2penrestr"+str(i))
    wait()
    if mode=="sample":
        data,_,_=practice(h,i,True)
        for arm in basis.PRESSED:
            net,rec=fit(i,arm,data,True)
            s=old.scores(net,data[0][0][:128])
            print(arm,len(rec["steps"]),s["logits"],s["diff"])
        return
    if not reverse:path.mkdir(exist_ok=True)
    data,images,docs,record=prepare(h,i,path,reverse)
    root=h/("v2penrest"+str(i))
    earlier=w.read(root/"exam.json")["proof"]
    method=dict(count=basis.COUNT,epochs=STEPS,batch=CHUNK,rate=RATE,voltage=basis.VOLTS,framework=str(torch.__version__))
    assert method==earlier["method"]
    head=dict(seed=i,proofs=record,method=method,files=fkeys(),runs={})
    head["cases"]=old.keep(path/"cases.json",docs,reverse)
    print("ready",i,mode,record["total"],len(docs),round(monotonic()-start,2),flush=True)
    elapsed={}
    for arm in reversed(basis.PRESSED)if reverse else basis.PRESSED:
        wait()
        t=monotonic()
        reference,digest=old.load(h,i,arm)
        assert digest==record["earlier"]
        saved=w.read(root/(arm+".json"))
        assert old.scores(reference,images[0])==saved["held"]
        new_controls=old.scores(reference,images[1])
        net,proof=fit(i,arm,data,False,wait)
        assert all(proof[k]==saved["practice"][k]for k in("orders","labels","start"))
        measured=dict(practice=proof,base=old.scores(net,images[0]),
                      extra=old.scores(net,images[1]),control=new_controls)
        file=path/(arm+".f32")
        if not reverse and not file.exists():assert w.dump_flat(file,net)==proof["final"]
        assert w.digest(file)==proof["final"]
        head["runs"][arm]=old.keep(path/(arm+".json"),measured,reverse)
        elapsed[arm]=monotonic()-t
        print("fit",i,arm,len(proof["steps"]),round(elapsed[arm],2),measured["extra"]["logits"],
              measured["extra"]["diff"],flush=True)
    if reverse:assert w.read(path/"exam.json")["proof"]==head
    out=path/(mode+".json")
    if out.exists():assert w.read(out)["proof"]==head
    else:w.write(out,dict(proof=head,seconds=monotonic()-start,elapsed=elapsed))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
