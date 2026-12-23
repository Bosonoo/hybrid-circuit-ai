"""WILLOW. Frozen WICKER factorial test. Alternatives exist only in the examiner."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicker_run as w
from wicker_run import c,cell


def variants(mask):
    for j,(jobs,tools)in enumerate(c.c.held()):
        records=[]
        for d,(a,b)in enumerate(c.c.DIRECTIONS):
            old=c.f.scene("common",j,d)
            new=c.f.scene("novel",j,d)
            forms=c.c.SETUP[j%4],c.c.UNSEEN[j%2]
            details=tuple(forms[int(bool(mask&(1<<k)))][k]for k in range(3))
            report=c.c.descriptions(jobs,tools,a,b,details)
            bank=new if mask&8 else old
            if mask in (0,15):assert report["setup"]==bank["setup"]
            assert c.target(old)==c.target(report)==c.target(new)
            for question in bank["ask"]:records.append((report["setup"]+" "+question,c.target(report)))
        yield records


def rates(net,x,n,examples):
    # Locate the two items only after the model has produced its ordinary answers.
    y,key,_,_=net.local(x)
    t=x.size(1)
    neighborhood=torch.cat([F.pad(y,(0,0,0,3))[:,j:j+t]for j in range(4)],-1)
    gates=net.take(neighborhood).sigmoid()[:,:,0]
    assert torch.allclose((gates[...,None]*key).sum(1),net.signals(x,n)[1],atol=1e-5,rtol=0.)
    records=[]
    for j,(line,(_,tool,_)) in enumerate(examples):
        words=c.words(line)
        assert len(words)==int(n[j])
        names={t[0]for t in c.c.DEVICES}
        good=c.c.DEVICES[tool][0]
        items={v for v in names if words.count(v)>=2}
        assert good in items and len(items)==2
        bad,=items-{good}
        def mention(word):
            a,b=[k for k,s in enumerate(words)if s==word]
            return float(gates[j,a]),float(gates[j,b])
        g1,g2=mention(good)
        b1,b2=mention(bad)
        records.append([g1,g2,b1,b2,float(gates[j,:n[j]].sum())])
    return records


def codes(z,y):
    v=z.reshape(-1,3,12)
    assert v.isfinite().all()
    prediction=v.argmax(-1)
    tie=v.eq(v.amax(-1,keepdim=True)).sum(-1).ne(1)
    good=prediction.eq(y)&~tie
    # One bit per request per answer class. The raw class tape stays private.
    bit=torch.tensor([1,2,4,8])[None,:,None]
    atoms=(good.reshape(4,4,3).long()*bit).sum(1)
    return dict(hit=atoms.tolist(),ties=int(tie.sum()),prediction=prediction.tolist(),
                raw=c.sha(w.values(z)))


@torch.inference_mode()
def panel(net,record,groups,base,mask,reverse):
    raw,batches,meta=w.data(groups)
    t=dict(rows={},deck=meta["deck"])
    for j in (reversed(range(24))if reverse else range(24)):
        x,n,y=w.inputs(raw,batches[j])
        a=net(x,n)
        normal=codes(a,y)
        values=dict(live=normal)
        if mask in (0,15):
            f="novel"if mask else "common"
            earlier=record["records"][f][str(j)]["reads"]["ordinary"]
            assert normal["raw"]==earlier["fingerprint"] and normal["prediction"]==earlier["answer"]
        if net.arm!="gru":
            m,q=net.signals(x,n)
            z,p=base[j]
            assert torch.equal(a,net.read(m,q))
            values.update(key=codes(net.read(m,p),y),bank=codes(net.read(z,q),y),rates=rates(net,x,n,groups[j]))
            if not mask:assert normal==values["key"]==values["bank"]
        t["rows"][str(j)]=values
    return t


def examine(h,i,arm,phase):
    reverse=phase=="replay"
    unit=h/f"v2wicker{i}"/arm
    cfg=w.read(unit/"fit.json")["proof"]
    assert cfg["weight"]==w.digest(unit/"model.pt")
    rec=w.read(unit/"exam.json")["proof"]
    assert rec==w.read(unit/"replay.json")["proof"]
    net=cell.make(i,arm)
    assert w.configure(i,net)==cfg["settings"]
    net.load_state_dict(torch.load(unit/"model.pt",map_location="cpu",weights_only=True),strict=True)
    net.eval()
    assert w.mass(net)==cfg["trained"]==rec["model"]
    base={}
    if arm!="gru":
        raw,v,_=w.data(variants(0))
        with torch.no_grad():
            for j,seq in enumerate(v):base[j]=net.signals(*w.inputs(raw,seq)[:2])
    start=monotonic()
    out=dict(model=w.mass(net),exam=w.digest(unit/"exam.json"),source=w.digest(Path(__file__)),seed=i,arm=arm,cells={})
    for mask in (reversed(range(16))if reverse else range(16)):
        out["cells"][str(mask)]=panel(net,rec,list(variants(mask)),base,mask,reverse)
    dt=monotonic()-start
    assert w.mass(net)==out["model"]
    path=h/f"v2willow{i}"/arm
    path.mkdir(exist_ok=True,parents=True)
    if reverse:assert w.read(path/"exam.json")["proof"]==out
    w.save(path/(phase+".json"),dict(proof=out,elapsed=dt))
    print("verified",phase,i,arm,round(dt,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=Path(sys.argv[1]).resolve()
    assert path==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    i=int(sys.argv[2])
    step=sys.argv[3]
    assert i in (1,2,3)and step in ("exam","replay")
    for a in (c.ARMS if step=="exam"else reversed(c.ARMS)):
        examine(path,i,a,step)
