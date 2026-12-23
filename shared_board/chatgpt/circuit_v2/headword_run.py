"""HEADWORD. Observe the auxiliary currents of the original frozen authors."""
from pathlib import Path
import os
import sys
from time import monotonic
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headword_cases as c
import titlepage_run as original
from titlepage_run import w,unique,raw,wait_disk
from titlepage_cell import matrix


def place(h,i,a):
    assert i in (1,2,3)and a in c.FITS
    return h/f"v2headword{i}"/a


def join(tok,archive,branches,rows):
    values=[[0,1,*tok(s),3,2]for s,z in rows]
    assert len({tuple(v)for v in values})==64
    for v,(_,ref)in zip(values,rows,strict=True):
        if ref["bits"]==0:
            assert v==archive[ref["step"]-1,ref["d"],:len(v)].tolist()
        elif ref["bits"]==15:
            assert v==branches["common"][ref["d"]][ref["j"]]
    return values


def score(net,values):
    x=matrix(values)
    # The transition sees just the observed sentence and three turn markers.
    # Reproduce the pre-answer state with no story present or sampled.
    _,state,_,_=net.stage(x,net.initial(len(x)),True)
    p=state[-1][-1]
    assert p.shape==(len(x),128)
    cap=net.intent.teacher(p).double()
    assert torch.isfinite(cap).all()
    return cap,p


def counts(cap,rows):
    out=[]
    breaks=cap.split((12,12,12,7),dim=1)
    for n,(_,ref)in enumerate(rows):
        sample=dict(ref)
        for field,h in zip(c.HEADS,breaks,strict=True):
            logits=h[n]
            target=ref[field]
            sample[field+"_win"]=int(logits.argmax())
            sample[field+"_prob"]=float(logits.softmax(0)[target])
            if field in ("person","device"):
                twin=rows[n^(1 if field=="person"else 3)][1]
                sample[field+"_gap"]=float(logits[target]-logits[twin[field]])
        out.append(sample)
    return out


@torch.inference_mode()
def apply(net,values,rows):
    # Independent batching, strip initial padding on a diverse small sample.
    scores=[]
    measured=[]
    for n in range(0,64,16):
        logits,p=score(net,values[n:n+16])
        scores.append(logits)
        measured.append(p)
    cap=torch.cat(scores)
    pick=torch.cat(measured)
    before=cap.clone()
    altered=[(s,dict(r,device=(r["device"]+1)%12,person=(r["person"]+1)%12))for s,r in rows]
    assert all(a[0]==b[0]for a,b in zip(rows,altered,strict=True))
    rep,_=score(net,values[:16])
    assert torch.equal(rep,cap[:16])
    drift=0.
    for idx in (0,21,42,63):
        small,single=score(net,[values[idx]])
        drift=max(drift,float((small[0]-cap[idx]).abs().max()),
                    float((single[0]-pick[idx]).abs().max()))
    assert drift<.001
    records=counts(cap,rows)
    assert counts(cap,altered)!=records and torch.equal(before,cap)
    return dict(rows=records,teacher=w.stamp(cap.tolist()),state=w.stamp(pick.tolist()),
                inputs=w.stamp(values),maxdiff=drift,symbols=sum(map(len,values)))


def examine(h,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert stage in ("exam","replay")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    begin=monotonic()
    model,_,deck,proof=original.signed(h,i,a)
    proof["code"].update({k:w.digest(Path(__file__).with_name(k+".py"))
                           for k in ("headword_cases","headword_run","titlepage_run")})
    earlier=c.examples(i)
    _,source,_,_=original.parent.paths(h,i)
    path=source/"dialogue.i16"
    assert w.read(source/"deck.json")["payload"][path.name]==w.digest(path)
    archive=np.fromfile(path,dtype="<i2").reshape(1024,8,768)
    tok=original.cases.check(h)
    root=place(h,i,a)
    if stage=="exam":root.mkdir(parents=True,exist_ok=True)
    proof["scenes"]={}
    for j in (range(10)if stage=="exam"else reversed(range(10))):
        wait_disk(h)
        rows=c.panel(earlier,j)
        values=join(tok,archive,deck,rows)
        data=apply(model,values,rows)
        f=root/f"panel{j}.json"
        if stage=="replay":assert f.exists()
        proof["scenes"][str(j)]=unique(f,raw(data))
        print("verified",i,a,stage,j,round(data["maxdiff"],7),round(monotonic()-begin,2),flush=True)
    assert w.flat(model)==proof["model"]
    if stage=="replay":assert proof==w.read(root/"exam.json")["proof"]
    f=root/(stage+".json")
    if f.exists():assert w.read(f)["proof"]==proof
    else:unique(f,raw(dict(proof=proof,seconds=monotonic()-begin)))


if __name__=="__main__":
    examine(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
