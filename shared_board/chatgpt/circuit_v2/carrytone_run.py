"""CARRYTONE. Trace the frozen votes under matched front and end controls.

Runs in simulation. The intervention changes the order of a neutral clause
and a directive. It never delivers device events or supplies a desired vote.
"""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import os
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carrytone_cases as cases
from damper_run import base,basis,world,w,freeze,screen,receive,KINDS,ARMS,methods,room

LIMIT=.0001


def scripts():
    return {**methods(),**{k:w.digest(Path(__file__).with_name(k+".py"))
                        for k in ("carrytone_cases","carrytone_run")}}


def load(h,i,k,a,ref):
    net,_=base.load(h,i,k)
    folder=h/f"v2damper{i}"
    key=k+"_"+a
    file=folder/(key+".json")
    assert ref["runs"][key]==w.digest(file)
    train=w.read(file)["training"]
    assert train["start"]==w.flat(net)
    if a!="start":
        w.load_flat(folder/(key+".f32"),net,basis.COUNT,train["trained"])
    assert w.flat(net)==train["trained"]
    return net,train["trained"]


def render(h,i,ref):
    atlas,sensors,binary,identity=base.inputs_at(h,i)
    assert ref["proofs"]["eye"]==identity
    pair=base.make(h/f"v2penrest{i}",i,binary,True)
    policy=SimpleNamespace(sensor=SimpleNamespace(old=sensors.old,encode=lambda x:x))
    def ids(q):return [k+8 for k in sensors.tokenizer.encode(q).ids]
    seen=set()
    for j,src in enumerate((base.cases.practice(i),world.practice(i))):
        examples=[ids(x)for x,_ in src]
        assert w.stamp(examples)==ref["proofs"]["course"][j]["cues"]
        seen.update(map(tuple,examples))
    turns=cases.check()
    cues=[]
    proof=[]
    for r,(style,k,n,length,y,line)in enumerate(turns):
        task=screen.plan(12+r%4)
        cfg=dict(task["display"][0],face=identity["face"])
        scene=screen.Desk(atlas,cfg,task["posts"][0][0])
        scene.down=scene.focus=True
        scene.break_in(line)
        light=scene.render()
        got=receive(policy,light,pair,True)
        planned=ids(line)
        overlap=int(tuple(planned)in seen)
        if style in ("early","late","change"):assert not overlap
        assert got
        sensor=ids(got)
        cues.append(sensor)
        proof.append(dict(row=r,style=style,j=k,n=n,span=length,y=y,
            exact=int(got==line),overlap=overlap,pieces=len(sensor),glyphs=len(line),
            scene=freeze(torch.from_numpy(light)),plan=w.stamp(planned),input=w.stamp(sensor)))
    return cues,proof


def rc(net,ids,serial):
    # Compare direct, serial and a third calculation using every signed
    # injection times its future survival, including its bias.
    e=net.wire(ids).tanh()
    context=torch.cat((F.pad(e[:,:-1],(0,0,1,0)),e),-1)
    drive,z=net.local(context).chunk(2,-1)
    rate=.7*z.neg().sigmoid()*ids.ne(0).unsqueeze(-1)
    deposit=(drive.tanh()*rate).double()
    keep=(1-rate).double()
    later=F.pad(keep.flip(1).cumprod(1).flip(1)[:,1:],(0,0,0,1),value=1.)
    out=(deposit*later).sum(1)
    before=[]
    level=torch.zeros_like(out)
    for d in range(ids.size(1)):
        before.append(level.clone())
        level=keep[:,d]*level+deposit[:,d]
    assert float((level-out).abs().max())<1e-10
    x=out.float()
    logits=net.out(net.normal(x+net.reduce(net.expand(x).tanh()).tanh()))
    maximum=float((logits-serial).abs().max())
    assert maximum<LIMIT
    evidence=[]
    for r in range(0,len(ids),2):
        a,b=ids[r:r+2]
        u,v=int(a.ne(0).sum()),int(b.ne(0).sum())
        old,new=u,v
        def pair(x,k):return (int(x[k-2])if k>=2 else 0,int(x[k-1]))
        while u>0 and v>0 and pair(a,u)==pair(b,v):
            u-=1
            v-=1
        assert old-u==new-v
        if old==u:
            left=out[r]-out[r+1]
            hold=torch.ones_like(left)
        else:
            left=before[u][r]-before[v][r+1]
            hold=keep[r,u:old].prod(0)
            assert (hold-keep[r+1,v:new].prod(0)).abs().max()<1e-7
        right=out[r]-out[r+1]
        gap=float((right-left*hold).abs().max())
        assert gap<LIMIT
        remaining=float(right.norm()/left.norm())if left.norm()>1e-12 else -1.
        evidence.append(dict(first=r,common=old-u,earlier=float(left.norm()),end=float(right.norm()),
                  remaining=remaining,hold=float(hold.mean()),gap=gap))
    return maximum,evidence


def test(net,k,cues,proof):
    x=basis.padded(cues)
    raw=net(x,True)
    probs=raw.softmax(1)[:,0]
    apart=float((raw-net(x)).abs().max())
    assert torch.isfinite(raw).all() and apart<LIMIT
    residual,overlap=rc(net,x,raw)if k=="rc"else (0.,[])
    focus=[row["row"]for row in proof if row["style"]in ("observed","matched")]
    hashes=[]
    for row in focus:
        seq=cues[row]
        for d in range(1,len(seq)+1):
            part=basis.padded([seq[:d]])
            log=net(part,True)
            if d==len(seq):assert float((log-raw[row]).abs().max())<LIMIT
            hashes.append(dict(row=row,piece=d,input=seq[d-1],value=float(log.softmax(1)[0,0])))
    return dict(outputs=raw.tolist(),stop=probs.tolist(),trace=hashes,pair=overlap,serial=apart,check=residual)

@torch.no_grad()
def run(h,i,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert mode in ("check","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    room.wait_disk(h)
    p=h/f"v2damper{i}"
    ref=w.read(p/"exam.json")["proof"]
    assert ref==w.read(p/"replay.json")["proof"]and ref["files"]==methods()
    cues,data=render(h,i,ref)
    path=h/f"v2carrytone{i}"
    reverse=mode=="replay"
    if mode=="exam":path.mkdir(exist_ok=True)
    manifest=dict(files=scripts(),seed=i,params=basis.COUNT,parent=w.digest(p/"replay.json"),
                  input=w.stamp(cues),cases=w.stamp(data),sets={})
    if mode!="check":manifest["deck"]=base.keep(path/"frames.json",data,reverse)
    print(i,mode,len(data),sum(q["exact"]for q in data),round(monotonic()-start,2),flush=True)
    pairs=[(k,a)for k in KINDS for a in ARMS if mode!="check"or a=="notice"]
    for k,a in reversed(pairs)if reverse else pairs:
        net,digest=load(h,i,k,a,ref)
        details=dict(weights=digest,**test(net,k,cues,data))
        assert w.flat(net)==digest
        if mode!="check":
            label=k+"_"+a
            manifest["sets"][label]=base.keep(path/(label+".json"),details,reverse)
        print(k,a,details["serial"],details["check"],flush=True)
    if mode=="check":return
    if reverse:assert manifest==w.read(path/"exam.json")["proof"]
    file=path/(mode+".json")
    if file.is_file():assert manifest==w.read(file)["proof"]
    else:w.write(file,dict(proof=manifest,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
